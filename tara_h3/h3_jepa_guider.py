"""TARA-H3 JEPA Guider: real-time inference-time guidance through TAEH3 + V-JEPA 2 (L10-14).

Drop-in replacement for CFGGuider on SamplerCustomAdvanced:
  - Decodes predicted x0_pred into RGB on CUDA in ~2-5 ms using ComfyUI's native TAEH3 (taeh3.safetensors).
  - Extracts spatially centered V-JEPA 2 intermediate features (layers 10, 12, 14) in ~65 ms (fwd + bwd).
  - Computes a pure dynamics / motion-transfer loss inside TARA_WHERE == 1 (1 - cos(d_t h_pred, d_t h_ref))
    and a scene-anchoring loss outside TARA_WHERE == 0 (1 - cos(h_pred, h_ref)), then applies a
    norm-stabilized gradient step directly to x0_pred — locking motion, pose, and facial expressions
    without RGB CFG color halos.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import h3_native_vision as _NV
from . import h3_vjepa2_where as _WHERE

_TAEH3_CACHE: dict[str, object] = {}
_VJEPA_GUIDER_CACHE: dict[str, object] = {}


def _list_taeh3_models() -> list[str]:
    try:
        import folder_paths  # type: ignore

        files = [f for f in folder_paths.get_filename_list("vae_approx") if "taeh3" in f.lower()]
        if files:
            # Prefer exact taeh3.safetensors first
            files.sort(key=lambda s: (s != "taeh3.safetensors", s))
            return files
    except Exception:
        pass
    return ["taeh3.safetensors"]


TAEH3_REPO_ID = "Kijai/MiniMax-H3-TAE"
TAEH3_HF_FILE = "vae_approx/taeh3.safetensors"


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
    # Auto-download official taeh3.safetensors from Kijai/MiniMax-H3-TAE into ComfyUI/models/vae_approx/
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


def _get_taeh3(taeh3_name: str, device: torch.device, dtype: torch.dtype):
    key = f"{taeh3_name}:{dtype}"
    model = _TAEH3_CACHE.get(key)
    if model is None:
        import comfy.utils  # type: ignore
        from comfy.sd import VAE  # type: ignore

        path = _resolve_taeh3_path(taeh3_name)
        sd = comfy.utils.load_torch_file(str(path))
        taeh3 = VAE(sd).first_stage_model.to(device=device, dtype=dtype).eval()
        taeh3.show_progress_bar = False
        for p in taeh3.parameters():
            p.requires_grad_(False)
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
        for p in model.parameters():
            p.requires_grad_(False)
        _VJEPA_GUIDER_CACHE[key] = model
    elif next(model.parameters()).device != device:
        model = model.to(device=device, dtype=dtype)
    return model


def _taeh3_decode_cuda(taeh3, x_lat: torch.Tensor) -> torch.Tensor:
    """Differentiable 100%-CUDA decode through TAEH3 (~2-5 ms for 16 latent frames).

    Args:
        x_lat: [1, 24, T_sub, H_lat, W_lat] on CUDA.
    Returns:
        rgb: [1, T_px, 3, H_px, W_px] in [0, 1] on CUDA.
    """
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


def _vjepa2_grid_features(
    vjepa,
    rgb_tchw: torch.Tensor,
    target_layers: tuple[int, ...] = (10, 12, 14),
) -> torch.Tensor:
    """Extract spatially centered L10-14 V-JEPA 2 features [T_tube, 16, 16, D] differentiably.

    Args:
        rgb_tchw: [T_px, 3, H, W] in [0, 1] on CUDA (T_px must be even, e.g. 16).
    """
    device = rgb_tchw.device
    dtype = next(vjepa.parameters()).dtype
    vid = F.interpolate(rgb_tchw.to(dtype), size=(256, 256), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=dtype).view(1, 3, 1, 1)
    vid_norm = ((vid - mean) / std).unsqueeze(0)  # [1, T_px, 3, 256, 256]

    hs = vjepa.forward_hidden_states(vid_norm, target_layers=target_layers)
    h = sum(F.normalize(hi.float(), dim=-1) for hi in hs) / float(len(hs))  # [1, T_j*256, D]
    T_j = h.shape[1] // 256
    h_grid = h[0].view(T_j, 16, 16, -1)
    # Spatially center per tubelet so guidance targets dynamics & structure, not global color shift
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
    guidance_scale: float,
    motion_weight: float,
    scene_weight: float,
    steps: str,
    where: torch.Tensor | None,
    taeh3_name: str,
    num_guide_frames: int,
    offload_after_step: bool,
):
    from comfy.samplers import CFGGuider  # type: ignore

    lo, hi = _parse_step_range(steps)
    n_guide = max(8, int(num_guide_frames) // 2 * 2)  # must be even for V-JEPA 2 tubelet_size=2

    class _JEPAGuider(CFGGuider):
        def __init__(self, model_patcher):
            super().__init__(model_patcher)
            self._step_idx = -1
            self._last_sigma = None
            self._ref_h: torch.Tensor | None = None
            self._ref_dh: torch.Tensor | None = None
            self._where_jepa: torch.Tensor | None = None

        def _ensure_reference_features(self, device: torch.device, dtype: torch.dtype):
            if self._ref_h is not None:
                return
            vjepa = _get_vjepa2(device, dtype)
            # images: [N, H, W, C] in [0, 1]
            n_px = int(images.shape[0])
            idx = torch.linspace(0, n_px - 1, n_guide).long()
            ref_rgb = images[idx][..., :3].permute(0, 3, 1, 2).to(device=device, dtype=dtype)
            with torch.no_grad():
                ref_h = _vjepa2_grid_features(vjepa, ref_rgb)  # [T_j, 16, 16, D]
            self._ref_h = ref_h.detach().cpu()
            self._ref_dh = F.normalize(ref_h[1:] - ref_h[:-1], dim=-1, eps=1e-6).detach().cpu()

            if where is not None:
                w3 = where.detach().float()
                if w3.ndim == 3:
                    T_j = int(ref_h.shape[0])
                    w_idx = torch.linspace(0, w3.shape[0] - 1, T_j).long()
                    w_sub = w3[w_idx][:, None]  # [T_j, 1, h, w]
                    w_16 = F.interpolate(w_sub, size=(16, 16), mode="bilinear", align_corners=False)[:, 0]
                    self._where_jepa = (w_16 >= 0.35).float().cpu()
            if offload_after_step:
                vjepa.to("cpu")

        def predict_noise(self, x, timestep, model_options={}, seed=None):
            sigma = float(timestep.flatten()[0])
            if self._last_sigma is None or sigma > self._last_sigma + 1e-6:
                self._step_idx = -1
            if self._last_sigma is None or abs(sigma - self._last_sigma) > 1e-6:
                self._step_idx += 1
            self._last_sigma = sigma
            n = self._step_idx

            denoised = super().predict_noise(x, timestep, model_options=model_options, seed=seed)

            if guidance_scale <= 0.0 or not (lo <= n <= hi):
                return denoised
            if motion_weight <= 0.0 and scene_weight <= 0.0:
                return denoised

            latent_shapes = getattr(self.inner_model, "latent_shapes", None)
            is_packed = bool(latent_shapes and len(latent_shapes) > 1 and torch.is_tensor(denoised) and denoised.ndim < 5)
            if is_packed:
                import comfy.utils  # type: ignore

                parts = comfy.utils.unpack_latents(denoised, latent_shapes)
                vid = parts[0]
            elif hasattr(denoised, "unbind") and not torch.is_tensor(denoised):
                parts = denoised.unbind()
                vid = parts[0]
            else:
                parts = None
                vid = denoised

            if not torch.is_tensor(vid) or vid.ndim != 5 or vid.shape[2] < 4:
                return denoised

            device = vid.device
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

            t0 = time.perf_counter()
            with torch.inference_mode(False):
                self._ensure_reference_features(device, dtype)
                taeh3 = _get_taeh3(taeh3_name, device, dtype)
                vjepa = _get_vjepa2(device, dtype)

            with torch.inference_mode(False), torch.enable_grad():
                ref_h = self._ref_h.detach().clone().to(device)
                ref_dh = self._ref_dh.detach().clone().to(device)
                T_j = int(ref_h.shape[0])
                vid_full = vid.detach().clone().to(dtype)
                T_lat, H_lat, W_lat = int(vid_full.shape[2]), int(vid_full.shape[3]), int(vid_full.shape[4])
                n_lat_sub = min(T_lat, n_guide)
                idx_lat = torch.linspace(0, T_lat - 1, n_lat_sub, device=device).long()
                # Compute gradient on the subsampled tensor, then smoothly interpolate
                # across ALL T_lat frames so no frame ever gets a discontinuous zero-grad jump.
                vid_sub = vid_full[:, :, idx_lat].detach().clone().requires_grad_(True)
                rgb = _taeh3_decode_cuda(taeh3, vid_sub)  # [1, T_px, 3, H, W]
                T_px = int(rgb.shape[1])
                idx_px = torch.linspace(0, T_px - 1, n_guide, device=device).long()
                pred_h = _vjepa2_grid_features(vjepa, rgb[0, idx_px])  # [T_j, 16, 16, D]
                pred_dh = F.normalize(pred_h[1:] - pred_h[:-1], dim=-1, eps=1e-6)

                if self._where_jepa is not None:
                    w_fg = self._where_jepa.detach().clone().to(device)  # [T_j, 16, 16]
                    w_bg = 1.0 - w_fg
                    w_fg_d = (w_fg[1:] + w_fg[:-1]).clamp(max=1.0)
                else:
                    w_fg = torch.ones((T_j, 16, 16), device=device)
                    w_bg = torch.zeros_like(w_fg)
                    w_fg_d = torch.ones((T_j - 1, 16, 16), device=device)

                # Motion / temporal-dynamics loss inside mask (color-invariant!)
                cos_m = (pred_dh * ref_dh).sum(dim=-1)  # [T_j-1, 16, 16]
                fg_denom = w_fg_d.sum().clamp(min=1.0)
                loss_motion = ((1.0 - cos_m) * w_fg_d).sum() / fg_denom

                # Scene-anchoring loss outside mask
                bg_denom = w_bg.sum()
                if bg_denom > 0.5:
                    cos_s = (pred_h * ref_h).sum(dim=-1)
                    loss_scene = ((1.0 - cos_s) * w_bg).sum() / bg_denom
                else:
                    loss_scene = torch.tensor(0.0, device=device)

                loss = float(motion_weight) * loss_motion + float(scene_weight) * loss_scene
                grad_sub = torch.autograd.grad(loss, vid_sub)[0]
                if n_lat_sub < T_lat:
                    grad = F.interpolate(
                        grad_sub.float(),
                        size=(T_lat, H_lat, W_lat),
                        mode="trilinear",
                        align_corners=True,
                    )
                else:
                    grad = grad_sub.float()

            if offload_after_step:
                taeh3.to("cpu")
                vjepa.to("cpu")

            dt_ms = (time.perf_counter() - t0) * 1000.0
            if torch.isfinite(grad).all() and grad.norm() > 1e-8:
                # Norm-stabilized update scaled by noise level so late steps stay crisp
                sigma_scale = max(0.25, min(1.0, sigma))
                step_mag = float(guidance_scale) * sigma_scale * (vid.float().norm() / (grad.float().norm() + 1e-6))
                vid_new = (vid.float() - step_mag * grad.float()).to(vid.dtype)
                print(
                    f"[TARA-H3 JEPAGuider] step {n} (sigma={sigma:.2f}): "
                    f"loss={loss.item():.4f} (motion={loss_motion.item():.4f}, scene={loss_scene.item():.4f}), "
                    f"dt={dt_ms:.1f}ms",
                    flush=True,
                )
                if is_packed:
                    import comfy.utils  # type: ignore

                    packed_new, _ = comfy.utils.pack_latents((vid_new, *parts[1:]))
                    return packed_new
                if parts is not None:
                    return denoised.__class__((vid_new, *parts[1:]))
                return vid_new

            print(f"[TARA-H3 JEPAGuider] step {n}: skipped (zero/non-finite grad), dt={dt_ms:.1f}ms", flush=True)
            return denoised

    guider = _JEPAGuider(model)
    guider.set_conds(positive, negative)
    guider.set_cfg(float(cfg))
    return guider


class TARAH3JEPAGuider:
    """Real-time JEPA Guider for MiniMax-H3 using TAEH3 + V-JEPA 2 (layers 10-14)."""

    DESCRIPTION = (
        "Drop-in replacement for CFGGuider on SamplerCustomAdvanced. Uses TAEH3 (~3 ms on CUDA) + "
        "V-JEPA 2 (layers 10-14, ~65 ms fwd+bwd) to guide x0_pred during every denoising step:\n"
        "• Inside TARA_WHERE == 1: locks temporal motion, pose, and facial expressions via V-JEPA 2 "
        "dynamics (color-invariant — no purple CFG edge halos!).\n"
        "• Outside TARA_WHERE == 0: anchors the background scene to <Video 1>.\n\n"
        "Tips:\n"
        "• Auto-downloads taeh3.safetensors from Kijai/MiniMax-H3-TAE into ComfyUI/models/vae_approx/ "
        "(or download manually: https://huggingface.co/Kijai/MiniMax-H3-TAE/blob/main/vae_approx/taeh3.safetensors).\n"
        "• Start with guidance_scale = 0.02-0.05, motion_weight = 1.0, scene_weight = 0.5.\n"
        "• Leave 'where' unconnected for full-video motion/style transfer.\n"
        "• If VRAM is tight (<= 16 GB), enable offload_after_step = True."
    )

    @classmethod
    def INPUT_TYPES(cls):
        tae_list = _list_taeh3_models()
        return {
            "required": {
                "model": (
                    "MODEL",
                    {"tooltip": "Model patched by TARAH3TemporalAlignment (and optionally LFH3LocalMassControl / TARAH3ShotIsolation)."},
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
                    {"tooltip": "Source video frames (<Video 1>, from TARAH3FitVideo) used to compute reference V-JEPA 2 dynamics once before step 0."},
                ),
                "guidance_scale": (
                    "FLOAT",
                    {
                        "default": 0.03,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": (
                            "Strength of the norm-stabilized JEPA gradient update on x0_pred (0.0 = off). "
                            "Tip: 0.02-0.05 locks motion & facial expressions subtly without pulling old textures back; "
                            "avoid values > 0.12 unless you want very strong motion lock."
                        ),
                    },
                ),
                "motion_weight": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.1,
                        "tooltip": (
                            "Weight of temporal dynamics matching (d_t h_pred vs d_t h_ref) inside where == 1. "
                            "Copies movement, rotation, and facial micro-expressions without copying old colors or logos."
                        ),
                    },
                ),
                "scene_weight": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.1,
                        "tooltip": (
                            "Weight of spatial-structure anchoring (h_pred vs h_ref) outside where == 0. "
                            "Keeps the background scene locked to <Video 1>. Set 0.0 if you want full-video restyling."
                        ),
                    },
                ),
                "steps": (
                    "STRING",
                    {
                        "default": "0-4",
                        "tooltip": (
                            "Zero-indexed denoising step range where JEPA guidance runs (e.g. '0-4' or '0-3' for 6-step Flex LoRA). "
                            "Skipping the final step (5) keeps fine texture crisp."
                        ),
                    },
                ),
            },
            "optional": {
                "where": (
                    "TARA_WHERE",
                    {
                        "tooltip": (
                            "Optional H3-aligned target mask (from OWLv2+V-JEPA2 or Mask->Where Bridge). "
                            "When omitted, motion_weight guides the entire video (ideal for full-frame motion transfer)."
                        ),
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
                        "tooltip": (
                            "Number of evenly sampled frames evaluated by TAEH3 + V-JEPA 2 per step. "
                            "16 takes ~70 ms/step; 24-32 gives denser temporal guidance for fast-cut videos."
                        ),
                    },
                ),
                "offload_after_step": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Move TAEH3 + V-JEPA 2 back to CPU after each step to save ~1.2 GB VRAM. "
                            "Keep False on 24 GB+ GPUs for ~70 ms/step speed."
                        ),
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
        guidance_scale,
        motion_weight,
        scene_weight,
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
            guidance_scale=guidance_scale,
            motion_weight=motion_weight,
            scene_weight=scene_weight,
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
