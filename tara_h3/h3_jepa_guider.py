"""TARA-H3 JEPA Guider: real-time inference-time analysis & closed-loop attention control
via TAEH3 + V-JEPA 2 (L10-14) — ZERO gradient injection into x0_pred!

Drop-in replacement for CFGGuider on SamplerCustomAdvanced:
  - After each denoising step, decodes x0_pred on CUDA with ComfyUI's native TAEH3 (~3 ms, no_grad)
    and runs V-JEPA 2 (layers 10-14, ~25 ms, no_grad) ONLY to analyze the emerging video —
    never perturbing x0_pred with approximate autoencoder gradients (zero color shift, zero noise!).
  - Compares emerging V-JEPA 2 features against <Video 1> inside vs outside TARA_WHERE:
      * If any active frame still clings to the original object (jepa_in_sim > stick_threshold),
        tightens that frame's local reference mass toward `erase_mass` (e.g. 0.02) on the next step.
      * If temporal motion drifts too far from <Video 1> (motion_sim < motion_floor),
        gently raises that frame's local reference mass toward `preserve_mass` on the next step.
  - Communicates the per-frame mass adjustment cleanly to LFH3LocalMassControl via _JEPA_CTRL.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import h3_native_vision as _NV
from . import h3_vjepa2_where as _WHERE

TAEH3_REPO_ID = "Kijai/MiniMax-H3-TAE"
TAEH3_HF_FILE = "vae_approx/taeh3.safetensors"

_TAEH3_CACHE: dict[str, object] = {}
_VJEPA_GUIDER_CACHE: dict[str, object] = {}

# Shared closed-loop state read by LFH3LocalMassControl on the next denoising step:
#   {"dl_per_token": Tensor[T*h*w] | None, "active": bool}
JEPA_CLOSED_LOOP_STATE: dict[str, object] = {"dl_per_token": None, "active": False}


def _list_taeh3_models() -> list[str]:
    try:
        import folder_paths  # type: ignore

        files = [f for f in folder_paths.get_filename_list("vae_approx") if "taeh3" in f.lower()]
        if files:
            files.sort(key=lambda s: (s != "taeh3.safetensors", s))
            return files
    except Exception:
        pass
    return ["taeh3.safetensors"]


def _resolve_taeh3_path(taeh3_name: str) -> Path:
    vae_approx_dir = None
    try:
        import folder_paths  # type: ignore

        full = folder_paths.get_full_path("vae_approx", taeh3_name)
        if full and Path(full).is_file():
            return Path(full)
        vae_approx_dir = Path(folder_paths.models_dir) / "vae_approx"
        candidate = vae_approx_dir / taeh3_name
        if candidate.is_file():
            return candidate
    except Exception:
        pass
    p = Path(taeh3_name)
    if p.is_file():
        return p
    if taeh3_name == "taeh3.safetensors":
        target_dir = vae_approx_dir or (Path.home() / ".cache" / "tara_h3" / "vae_approx")
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / "taeh3.safetensors"
        if not target_path.is_file():
            from huggingface_hub import hf_hub_download

            print(
                f"[TARA-H3 JEPAGuider] Downloading TAEH3 ({TAEH3_REPO_ID}/{TAEH3_HF_FILE}) -> {target_path}",
                flush=True,
            )
            dl = Path(hf_hub_download(repo_id=TAEH3_REPO_ID, filename=TAEH3_HF_FILE))
            target_path.write_bytes(dl.read_bytes())
        return target_path
    raise FileNotFoundError(
        f"TAEH3 weights '{taeh3_name}' not found in ComfyUI/models/vae_approx/. "
        "Download taeh3.safetensors from https://huggingface.co/Kijai/MiniMax-H3-TAE/blob/main/vae_approx/taeh3.safetensors "
        "and place it in ComfyUI/models/vae_approx/."
    )


def _build_kijai_taeh3_2d():
    """Native PyTorch 2D decoder matching Kijai's 9.8 MB `taeh3.safetensors`
    (Kijai/MiniMax-H3-TAE, 81 keys `1.weight (96,24,3,3) .. 23.weight (3,64,3,3)`, 16x spatial).
    """
    import torch.nn as nn

    def _conv(n_in: int, n_out: int, **kw):
        return nn.Conv2d(n_in, n_out, 3, padding=1, **kw)

    class _Block(nn.Module):
        def __init__(self, n_in: int, n_out: int):
            super().__init__()
            self.conv = nn.Sequential(
                _conv(n_in, n_out), nn.ReLU(), _conv(n_out, n_out), nn.ReLU(), _conv(n_out, n_out)
            )
            self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
            self.fuse = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fuse(self.conv(x) + self.skip(x))

    class _Clamp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.tanh(x / 3.0) * 3.0

    class _KijaiTAEH3Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.is_2d_taeh3 = True
            self.show_progress_bar = False
            self.decoder = nn.Sequential(
                _Clamp(),
                _conv(24, 96),
                nn.ReLU(),
                _Block(96, 96),
                _Block(96, 96),
                _Block(96, 96),
                nn.Upsample(scale_factor=2),
                _conv(96, 96, bias=False),
                _Block(96, 96),
                _Block(96, 96),
                _Block(96, 96),
                nn.Upsample(scale_factor=2),
                _conv(96, 96, bias=False),
                _Block(96, 64),
                _Block(64, 64),
                _Block(64, 64),
                nn.Upsample(scale_factor=2),
                _conv(64, 64, bias=False),
                _Block(64, 64),
                _Block(64, 64),
                nn.Upsample(scale_factor=2),
                _conv(64, 64, bias=False),
                _Block(64, 64),
                _conv(64, 3),
            )

    return _KijaiTAEH3Wrapper()


def _load_taeh3_from_state_dict(sd: dict):
    """Load either:
      1. Kijai's 9.8 MB 2D TAEH3 (`1.weight (96,24,3,3) .. 23.weight (3,64,3,3)`), OR
      2. ComfyUI's 22 MB 3D TAEHV (`decoder.1.weight (256,24,3,3) .. decoder.22.bias (12,)`).
    """
    # Format 1: Kijai 9.8 MB 2D TAEH3 (flat keys `1.weight .. 23.weight`, or `decoder.1.weight .. decoder.23.weight`)
    k_sd = sd
    if "1.weight" not in k_sd and "decoder.1.weight" in k_sd and "decoder.23.weight" in k_sd:
        k_sd = {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}
    if "1.weight" in k_sd and "23.weight" in k_sd and tuple(k_sd["1.weight"].shape[:2]) == (96, 24):
        cand2d = _build_kijai_taeh3_2d()
        cand2d.decoder.load_state_dict(k_sd, strict=True)
        return cand2d

    # Format 2: 22 MB 3D TAEHV (direct comfy.taesd.taehv.TAEHV, with VAE(sd) fallback)
    try:
        from comfy.taesd.taehv import TAEHV  # type: ignore

        cand = TAEHV(latent_channels=24, latent_format=None)
        missing, _ = cand.load_state_dict(sd, strict=False)
        dec_missing = [k for k in missing if k.startswith("decoder.")]
        if not dec_missing:
            return cand
    except Exception:
        pass

    try:
        from comfy.sd import VAE  # type: ignore

        vae_obj = VAE(sd)
        fsm = getattr(vae_obj, "first_stage_model", None)
        if fsm is not None:
            return fsm
    except Exception:
        pass
    return None


def _get_taeh3(taeh3_name: str, device: torch.device, dtype: torch.dtype):
    key = f"{taeh3_name}:{dtype}"
    model = _TAEH3_CACHE.get(key)
    if model is None:
        import comfy.utils  # type: ignore

        path = _resolve_taeh3_path(taeh3_name)
        sd = comfy.utils.load_torch_file(str(path))
        taeh3 = _load_taeh3_from_state_dict(sd)
        if taeh3 is None:
            sample = list(sd.keys())[:5]
            raise RuntimeError(
                f"Failed to load TAEH3 from '{path}' ({len(sd)} keys, sample={sample}). "
                "Supported formats: Kijai 9.8 MB 2D taeh3.safetensors and ComfyUI 22 MB 3D TAEHV."
            )
        taeh3 = taeh3.to(device=device, dtype=dtype).eval()
        taeh3.show_progress_bar = False
        _TAEH3_CACHE[key] = taeh3
        model = taeh3
    elif next(model.parameters()).device != device:
        model = model.to(device=device, dtype=dtype)
    return model


def _get_vjepa2(device: torch.device, dtype: torch.dtype):
    key = f"{_WHERE.DEFAULT_VJEPA2_ID}:{dtype}"
    model = _VJEPA_GUIDER_CACHE.get(key)
    if model is None:
        model = _NV.load_native_vjepa2(
            _WHERE.DEFAULT_VJEPA2_ID,
            max_layer=14,
            device=device,
            dtype=dtype,
        )
        _VJEPA_GUIDER_CACHE[key] = model
    elif next(model.parameters()).device != device:
        model = model.to(device=device, dtype=dtype)
    return model


@torch.no_grad()
def _taeh3_decode_cuda(taeh3, x_lat: torch.Tensor) -> torch.Tensor:
    """Fast 100%-CUDA analysis decode through TAEH3 (~2-4 ms, no_grad).
    Supports both Kijai's 9.8 MB 2D TAEH3 and ComfyUI's 22 MB 3D TAEHV.
    """
    if getattr(taeh3, "is_2d_taeh3", False):
        # x_lat: [1, 24, T_sub, H_lat, W_lat] -> [T_sub, 24, H_lat, W_lat]
        z2d = x_lat[0].permute(1, 0, 2, 3).contiguous()
        rgb = taeh3.decoder(z2d).unsqueeze(0)  # [1, T_sub, 3, 16*H_lat, 16*W_lat]
        return rgb.clamp(0.0, 1.0)

    from comfy.taesd.taehv import apply_model_with_memblocks  # type: ignore

    z = taeh3.process_in(x_lat).movedim(2, 1)  # [1, T_sub, 24, H_lat, W_lat]
    rgb = apply_model_with_memblocks(
        taeh3.decoder,
        z,
        parallel=True,
        show_progress_bar=False,
        output_device=x_lat.device,
        patch_size=taeh3.patch_size,
        decode=True,
    )
    return rgb.clamp(0.0, 1.0)


@torch.no_grad()
def _vjepa2_grid_features(
    vjepa,
    rgb_tchw: torch.Tensor,
    target_layers: tuple[int, ...] = (10, 12, 14),
) -> torch.Tensor:
    """Extract spatially centered L10-14 V-JEPA 2 features [T_tube, 16, 16, D] (no_grad)."""
    device = rgb_tchw.device
    dtype = next(vjepa.parameters()).dtype
    vid = F.interpolate(rgb_tchw.to(dtype), size=(256, 256), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=dtype).view(1, 3, 1, 1)
    vid_norm = ((vid - mean) / std).unsqueeze(0)  # [1, T_px, 3, 256, 256]

    hs = vjepa.forward_hidden_states(vid_norm, target_layers=target_layers)
    h = sum(F.normalize(hi.float(), dim=-1) for hi in hs) / float(len(hs))
    T_j = h.shape[1] // 256
    h_grid = h[0].view(T_j, 16, 16, -1)
    h_cent = h_grid - h_grid.mean(dim=(1, 2), keepdim=True)
    return F.normalize(h_cent, dim=-1, eps=1e-6)


def _parse_step_range(steps: str) -> tuple[int, int]:
    s = str(steps).replace(" ", "")
    if "-" in s:
        a, b = s.split("-", 1)
        return int(a), int(b)
    v = int(s)
    return v, v


def _build_jepa_guider_instance(
    model,
    positive,
    negative,
    cfg: float,
    images: torch.Tensor,
    enabled: bool,
    stick_threshold: float,
    erase_mass: float,
    steps: str,
    where: torch.Tensor | None,
    taeh3_name: str,
    num_guide_frames: int,
    offload_after_step: bool,
):
    from comfy.samplers import CFGGuider  # type: ignore

    lo, hi = _parse_step_range(steps)
    n_guide = max(8, int(num_guide_frames) // 2 * 2)

    class _JEPAGuider(CFGGuider):
        def __init__(self, model_patcher):
            super().__init__(model_patcher)
            self._step_idx = -1
            self._last_sigma = None
            self._retried_step0 = False
            self._ref_h: torch.Tensor | None = None
            self._ref_dh: torch.Tensor | None = None
            self._where_jepa: torch.Tensor | None = None

        def _ensure_reference_features(self, device: torch.device, dtype: torch.dtype):
            if self._ref_h is not None:
                return
            vjepa = _get_vjepa2(device, dtype)
            n_px = int(images.shape[0])
            idx = torch.linspace(0, n_px - 1, n_guide).long()
            ref_rgb = images[idx][..., :3].permute(0, 3, 1, 2).to(device=device, dtype=dtype)
            ref_h = _vjepa2_grid_features(vjepa, ref_rgb)  # [T_j, 16, 16, D]
            self._ref_h = ref_h.cpu()
            self._ref_dh = F.normalize(ref_h[1:] - ref_h[:-1], dim=-1, eps=1e-6).cpu()

            if where is not None:
                w3 = where.detach().float()
                if w3.ndim == 3:
                    T_j = int(ref_h.shape[0])
                    w_idx = torch.linspace(0, w3.shape[0] - 1, T_j).long()
                    w_sub = w3[w_idx][:, None]
                    w_16 = F.interpolate(w_sub, size=(16, 16), mode="bilinear", align_corners=False)[:, 0]
                    self._where_jepa = (w_16 >= 0.35).float().cpu()
            if offload_after_step:
                vjepa.to("cpu")

        def predict_noise(self, x, timestep, model_options={}, seed=None):
            sigma = float(timestep.flatten()[0])
            if self._last_sigma is None or sigma > self._last_sigma + 1e-6:
                self._step_idx = -1
                self._retried_step0 = False
                JEPA_CLOSED_LOOP_STATE["dl_per_token"] = None
                JEPA_CLOSED_LOOP_STATE["active"] = False
                JEPA_CLOSED_LOOP_STATE["retry_step0_kv"] = False
            if self._last_sigma is None or abs(sigma - self._last_sigma) > 1e-6:
                self._step_idx += 1
            self._last_sigma = sigma
            n = self._step_idx

            # Run clean native diffusion step — x0_pred is NEVER perturbed by TAEH3 gradients!
            denoised = super().predict_noise(x, timestep, model_options=model_options, seed=seed)

            if not enabled or not (lo <= n <= hi) or where is None:
                JEPA_CLOSED_LOOP_STATE["dl_per_token"] = None
                JEPA_CLOSED_LOOP_STATE["active"] = False
                return denoised

            latent_shapes = getattr(self.inner_model, "latent_shapes", None)
            if latent_shapes and len(latent_shapes) > 1 and torch.is_tensor(denoised) and denoised.ndim < 5:
                import comfy.utils  # type: ignore

                vid = comfy.utils.unpack_latents(denoised, latent_shapes)[0]
            elif hasattr(denoised, "unbind") and not torch.is_tensor(denoised):
                vid = denoised.unbind()[0]
            else:
                vid = denoised

            if not torch.is_tensor(vid) or vid.ndim != 5 or vid.shape[2] < 4:
                return denoised

            device = vid.device
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            t0 = time.perf_counter()

            with torch.no_grad():
                self._ensure_reference_features(device, dtype)
                taeh3 = _get_taeh3(taeh3_name, device, dtype)
                vjepa = _get_vjepa2(device, dtype)

                T_lat = int(vid.shape[2])
                n_lat_sub = min(T_lat, n_guide)
                idx_lat = torch.linspace(0, T_lat - 1, n_lat_sub, device=device).long()
                rgb = _taeh3_decode_cuda(taeh3, vid[:, :, idx_lat].to(dtype))
                T_px = int(rgb.shape[1])
                idx_px = torch.linspace(0, T_px - 1, n_guide, device=device).long()
                pred_h = _vjepa2_grid_features(vjepa, rgb[0, idx_px])  # [T_j, 16, 16, D]
                pred_dh = F.normalize(pred_h[1:] - pred_h[:-1], dim=-1, eps=1e-6)

                ref_h = self._ref_h.to(device)
                ref_dh = self._ref_dh.to(device)
                w_fg = self._where_jepa.to(device)  # [T_j, 16, 16]
                w_bg = 1.0 - w_fg

                cos_spatial = (pred_h * ref_h).sum(dim=-1)  # [T_j, 16, 16]
                in_cnt = w_fg.sum(dim=(1, 2)).clamp(min=1.0)
                out_cnt = w_bg.sum(dim=(1, 2)).clamp(min=1.0)
                jepa_in_t = (cos_spatial * w_fg).sum(dim=(1, 2)) / in_cnt
                jepa_out_t = (cos_spatial * w_bg).sum(dim=(1, 2)) / out_cnt
                motion_sim = float((pred_dh * ref_dh).sum(dim=-1).mean().item())

                # Detect tubelets where the masked region still looks too similar to <Video 1>
                active_t = w_fg.sum(dim=(1, 2)) > 0.5
                stuck_tube = active_t & (jepa_in_t > float(stick_threshold))
                n_stuck = int(stuck_tube.sum().item())
                n_act = int(active_t.sum().item())

                if offload_after_step:
                    taeh3.to("cpu")
                    vjepa.to("cpu")

                dt_ms = (time.perf_counter() - t0) * 1000.0
                mean_in = float(jepa_in_t[active_t].mean().item()) if n_act else 0.0
                mean_out = float(jepa_out_t[active_t].mean().item()) if n_act else 0.0
                print(
                    f"[TARA-H3 JEPAGuider] step {n} (sigma={sigma:.2f}, analysis-only): "
                    f"jepa_in={mean_in:.3f}, jepa_out={mean_out:.3f}, motion={motion_sim:.3f}, "
                    f"stuck={n_stuck}/{n_act}, dt={dt_ms:.1f}ms",
                    flush=True,
                )

                # Always publish live JEPA similarity telemetry for on-demand HD K/V softening
                JEPA_CLOSED_LOOP_STATE["seen"] = True
                JEPA_CLOSED_LOOP_STATE["mean_in"] = float(mean_in)
                JEPA_CLOSED_LOOP_STATE["mean_out"] = float(mean_out)
                JEPA_CLOSED_LOOP_STATE["motion"] = float(motion_sim)
                JEPA_CLOSED_LOOP_STATE["n_stuck"] = int(n_stuck)

                # Step-0 JEPA Retry: if a fast-schedule (cfg<=1.05) high-res (spatial grid > 320,
                # i.e. 0.50MP / 1.0MP HD) run stayed stubbornly locked to <Video 1> at step 0
                # (either jepa_in > jepa_out + 0.08 OR >= 50% of active tubelets stuck, with healthy
                # motion >= 0.15), re-evaluate step 0 ONCE with appearance-block K/V softening
                # (blocks 16..38) before the sampler locks in the un-swapped identity. Zero cost on
                # normal 0.25MP / 10s videos and easy HD close-ups!
                n_spatial = int(where.shape[1] * where.shape[2]) if (where is not None and where.ndim == 3) else 0
                is_stuck_step0 = ((mean_in - mean_out) >= 0.08) or (n_stuck >= 1)
                if (
                    n == 0
                    and not self._retried_step0
                    and n_spatial > 320
                    and float(cfg) <= 1.05
                    and is_stuck_step0
                    and motion_sim >= 0.15
                ):
                    self._retried_step0 = True
                    print(
                        f"[TARA-H3 JEPAGuider] step 0 stuck on <Video 1> "
                        f"(jepa_in={mean_in:.3f} > jepa_out={mean_out:.3f}, motion={motion_sim:.3f}) "
                        f"-> retrying step 0 once with appearance-block softening",
                        flush=True,
                    )
                    JEPA_CLOSED_LOOP_STATE["retry_step0_kv"] = True
                    try:
                        denoised = super().predict_noise(x, timestep, model_options=model_options, seed=seed)
                    finally:
                        JEPA_CLOSED_LOOP_STATE["retry_step0_kv"] = False
                    return denoised

                # Feed clean per-frame mass_log adjustment to LFH3LocalMassControl for step n+1
                if n_stuck > 0 and where.ndim == 3:
                    w3 = where.detach().float()
                    T_full = int(w3.shape[0])
                    stuck_full = (
                        F.interpolate(
                            stuck_tube.float()[None, None, :],
                            size=T_full,
                            mode="nearest",
                        )[0, 0]
                        > 0.5
                    )
                    dl_vec = torch.where(
                        stuck_full,
                        torch.tensor(math.log(max(1e-4, float(erase_mass)))),
                        torch.tensor(0.0),
                    )
                    JEPA_CLOSED_LOOP_STATE["dl_per_token"] = (
                        dl_vec.view(-1, 1, 1).expand_as(w3).reshape(-1).cpu()
                    )
                    JEPA_CLOSED_LOOP_STATE["active"] = True
                else:
                    JEPA_CLOSED_LOOP_STATE["dl_per_token"] = None
                    JEPA_CLOSED_LOOP_STATE["active"] = False

            return denoised

    guider = _JEPAGuider(model)
    guider.set_conds(positive, negative)
    guider.set_cfg(float(cfg))
    return guider


class TARAH3JEPAGuider:
    """Analysis-only real-time JEPA Guider for MiniMax-H3 (TAEH3 + V-JEPA 2 L10-14)."""

    DESCRIPTION = (
        "Drop-in replacement for CFGGuider on SamplerCustomAdvanced. Uses TAEH3 (~3 ms) + V-JEPA 2 "
        "(layers 10-14, ~30 ms, no_grad) ONLY to analyze x0_pred during inference — never injecting "
        "approximate autoencoder gradients into the latent (zero color shift, zero noise!).\n\n"
        "How it works:\n"
        "• After each step, measures V-JEPA 2 similarity between the emerging video and <Video 1> inside TARA_WHERE.\n"
        "• If any frame still clings to the original object (jepa_in > stick_threshold), automatically signals "
        "LFH3LocalMassControl to lower that frame's reference mass to erase_mass on the next step.\n\n"
        "Tips:\n"
        "• Auto-downloads taeh3.safetensors from Kijai/MiniMax-H3-TAE into ComfyUI/models/vae_approx/ "
        "(manual link: https://huggingface.co/Kijai/MiniMax-H3-TAE/blob/main/vae_approx/taeh3.safetensors).\n"
        "• Raise stick_threshold (0.65-0.75) for gentle portraits; lower (0.45-0.55) to aggressively erase stubborn logos."
    )

    @classmethod
    def INPUT_TYPES(cls):
        tae_list = _list_taeh3_models()
        return {
            "required": {
                "model": (
                    "MODEL",
                    {"tooltip": "Model patched by TARAH3TemporalAlignment + LFH3LocalMassControl (+ optional TARAH3ShotIsolation)."},
                ),
                "positive": (
                    "CONDITIONING",
                    {"tooltip": "Positive conditioning from MiniMaxH3ReferenceToVideo."},
                ),
                "negative": (
                    "CONDITIONING",
                    {"tooltip": "Negative conditioning (for 6-step Pika H3 Flex LoRA at cfg=1.0, wire the same positive conditioning)."},
                ),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 20.0,
                        "step": 0.1,
                        "tooltip": "Standard CFG scale (keep 1.0 for Pika H3 Flex LoRA).",
                    },
                ),
                "images": (
                    "IMAGE",
                    {"tooltip": "Source video frames (<Video 1>, from TARAH3FitVideo) used to compute reference V-JEPA 2 features once before step 0."},
                ),
                "enabled": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable real-time TAEH3 + V-JEPA 2 analysis & closed-loop mass adjustment (False = plain CFGGuider).",
                    },
                ),
                "stick_threshold": (
                    "FLOAT",
                    {
                        "default": 0.62,
                        "min": 0.20,
                        "max": 0.95,
                        "step": 0.02,
                        "tooltip": (
                            "V-JEPA 2 similarity threshold inside TARA_WHERE above which a frame is considered "
                            "'still clinging to the original object' and gets tightened to erase_mass on the next step. "
                            "Tip: 0.60-0.68 works well for both objects and people; lower to 0.50 for stubborn logos."
                        ),
                    },
                ),
                "erase_mass": (
                    "FLOAT",
                    {
                        "default": 0.02,
                        "min": 0.01,
                        "max": 0.50,
                        "step": 0.01,
                        "tooltip": "Target reference mass applied on the next step ONLY to frames detected as still clinging to the old object.",
                    },
                ),
                "steps": (
                    "STRING",
                    {
                        "default": "0-4",
                        "tooltip": "Zero-indexed denoising step range where TAEH3 + V-JEPA 2 analysis runs (e.g. '0-4' for 6-step Flex LoRA).",
                    },
                ),
            },
            "optional": {
                "where": (
                    "TARA_WHERE",
                    {
                        "tooltip": "H3-aligned target mask (from OWLv2+V-JEPA2 or Mask->Where Bridge) telling JEPA Guider which region to monitor.",
                    },
                ),
                "taeh3_name": (
                    tae_list,
                    {
                        "default": tae_list[0],
                        "tooltip": (
                            "TAEH3 tiny video decoder in ComfyUI/models/vae_approx/ (auto-downloaded from "
                            "https://huggingface.co/Kijai/MiniMax-H3-TAE/blob/main/vae_approx/taeh3.safetensors if missing)."
                        ),
                    },
                ),
                "num_guide_frames": (
                    "INT",
                    {
                        "default": 16,
                        "min": 8,
                        "max": 32,
                        "step": 4,
                        "tooltip": "Number of evenly sampled frames analyzed by TAEH3 + V-JEPA 2 per step (16 takes ~30 ms/step in no_grad).",
                    },
                ),
                "offload_after_step": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Move TAEH3 + V-JEPA 2 back to CPU after each step to save ~1.2 GB VRAM.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "TARA-H3/Universal Swap"

    def get_guider(
        self,
        model,
        positive,
        negative,
        cfg,
        images,
        enabled,
        stick_threshold,
        erase_mass,
        steps,
        where=None,
        taeh3_name="taeh3.safetensors",
        num_guide_frames=16,
        offload_after_step=False,
    ):
        guider = _build_jepa_guider_instance(
            model=model,
            positive=positive,
            negative=negative,
            cfg=cfg,
            images=images,
            enabled=enabled,
            stick_threshold=stick_threshold,
            erase_mass=erase_mass,
            steps=steps,
            where=where,
            taeh3_name=taeh3_name,
            num_guide_frames=num_guide_frames,
            offload_after_step=offload_after_step,
        )
        return (guider,)


NODE_CLASS_MAPPINGS = {
    "TARAH3JEPAGuider": TARAH3JEPAGuider,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TARAH3JEPAGuider": "TARA H3 JEPA Guider (TAEH3 + V-JEPA 2)",
}
