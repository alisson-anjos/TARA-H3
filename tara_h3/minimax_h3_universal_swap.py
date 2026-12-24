"""Universal training-free video object & character swap nodes for TARA-H3.

Provides five composable ComfyUI nodes backed by:
  - Qwen3-VL Swap Roles Plato's Key (Alissonerdx/TE-PK-Minimax-H3, auto-downloaded)
  - Open-vocabulary OWLv2 + V-JEPA 2 (layers 10-14) spatio-temporal tracking
  - Optional pixel-accurate MASK bridge for SuperSAM (Molmo3-4B + SAM 3.1) / SAM 3
  - Automatic timed prompt formatting (LFH3AutoTimedPrompt)
  - Exact per-token TARA reference mass & automatic structure guidance (LFH3LocalMassControl)
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from pathlib import Path
import sys
import zlib

import torch
import torch.nn.functional as F

from . import h3_swap_roles as _ROLES
from . import h3_vjepa2_where as _WHERE

PLATOS_KEY_REPO_ID = "Alissonerdx/TE-PK-Minimax-H3"
PLATOS_KEY_FILE = "qwen3vl/h3_swap_roles_qwen3vl_pk.safetensors"
PLATOS_KEY_TOKENIZER_TENSOR = "tokenizer_json_zlib"

_VJEPA_CACHE: dict[str, torch.Tensor] = {}
_OWL_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

_OWL_MODELS = [
    "google/owlv2-large-patch14-ensemble",
    "google/owlv2-base-patch16-ensemble",
]


def _default_platos_key_dir() -> Path:
    try:
        import folder_paths  # type: ignore

        base = Path(folder_paths.models_dir) / "clip_projections"
    except Exception:
        base = Path.home() / ".cache" / "tara_h3" / "clip_projections"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _ensure_platos_key_file(repo_id: str = PLATOS_KEY_REPO_ID) -> Path:
    """Return local safetensors path in ComfyUI/models/clip_projections/,
    downloading the single-file Plato's Key (with embedded tokenizer) from HuggingFace if missing.
    """
    local_dir = _default_platos_key_dir()
    pk_path = local_dir / "h3_swap_roles_qwen3vl_pk.safetensors"

    if not pk_path.is_file():
        from huggingface_hub import hf_hub_download

        print(f"[TARA-H3] Downloading Qwen3-VL Swap Roles Plato's Key -> {pk_path}", flush=True)
        dl_pk = Path(hf_hub_download(repo_id=repo_id, filename=PLATOS_KEY_FILE))
        pk_path.write_bytes(dl_pk.read_bytes())
    return pk_path


@lru_cache(maxsize=1)
def _load_swap_roles_model():
    from safetensors import safe_open
    from tokenizers import Tokenizer

    pk_path = _ensure_platos_key_file()
    with safe_open(str(pk_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format") != _ROLES.FORMAT:
            raise ValueError(f"Incompatible Plato's Key format: {meta.get('format')!r}")
        expected_sha = meta.get("tokenizer_sha256", "")
        keys = list(f.keys())

        if PLATOS_KEY_TOKENIZER_TENSOR in keys:
            raw_tok = zlib.decompress(bytes(f.get_tensor(PLATOS_KEY_TOKENIZER_TENSOR).numpy()))
            actual_sha = hashlib.sha256(raw_tok).hexdigest()
            if expected_sha and expected_sha != actual_sha:
                raise ValueError(
                    f"Embedded Qwen3-VL tokenizer SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
                )
            tok = Tokenizer.from_str(raw_tok.decode("utf-8"))
        else:
            # Legacy fallback for older .safetensors without embedded tokenizer_json_zlib
            tok_path = pk_path.parent / "h3_swap_roles_qwen3vl_tokenizer.json"
            if not tok_path.is_file():
                tok_path = pk_path.parent / "tokenizer.json"
            if not tok_path.is_file():
                raise FileNotFoundError(
                    f"{pk_path} does not contain embedded '{PLATOS_KEY_TOKENIZER_TENSOR}' "
                    f"and no external tokenizer.json was found in {pk_path.parent}. "
                    f"Delete {pk_path} to re-download the bundled single-file Plato's Key."
                )
            actual_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
            if expected_sha and expected_sha != actual_sha:
                raise ValueError(
                    f"Qwen3-VL tokenizer SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
                )
            tok = Tokenizer.from_file(str(tok_path))

        key = {k: f.get_tensor(k) for k in keys if k != PLATOS_KEY_TOKENIZER_TENSOR}
    return tok, key


class LFH3SwapRoles:
    """Extracts (source, replacement) roles from a 1-line swap instruction in <1 ms on CPU
    using the Qwen3-VL Swap Roles Plato's Key (auto-downloaded from Alissonerdx/TE-PK-Minimax-H3).
    """

    DESCRIPTION = (
        "Parses a 1-line swap instruction into (source, replacement) roles in <1 ms on CPU (0 MB VRAM) "
        "using a single-file Qwen3-VL Plato's Key (auto-downloaded to ComfyUI/models/clip_projections/).\n\n"
        "Tips:\n"
        "• If a compound noun gets trimmed (e.g. 'snack bag' -> 'bag') or you get a role error, "
        "switch mode -> 'manual' and type source & replacement directly."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "instruction": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Transform phone into book.",
                        "tooltip": (
                            "1-line swap instruction in English or Portuguese, e.g. 'Transform phone into book.', "
                            "'Replace the woman with the pink hair woman', or 'Replace green can with a can of soda'. "
                            "Tip: Keep it short and clear; if a compound phrase is misread, switch mode to 'manual'."
                        ),
                    },
                ),
                "mode": (
                    ["contextual", "original", "manual"],
                    {
                        "tooltip": (
                            "'contextual' (default): auto-extracts (source, replacement) with the Qwen3-VL Plato's Key. "
                            "'manual': uses the source and replacement fields below directly (best for compound phrases "
                            "like 'man in brown jacket' or 'green can'). "
                            "'original': passes instruction through untouched without role extraction."
                        ),
                    },
                ),
                "source": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "Used only when mode = 'manual'. Exact object or person in <Video 1> to track and replace "
                            "(e.g. 'green can', 'woman', 'snack bag')."
                        ),
                    },
                ),
                "replacement": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "Used only when mode = 'manual'. What the source should become based on <Picture 1> "
                            "(e.g. 'a red and blue soda can', 'pink hair woman')."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "source", "replacement")
    FUNCTION = "process"
    CATEGORY = "TARA-H3/Universal Swap"

    def process(self, instruction, mode, source, replacement):
        if mode == "original":
            return (instruction, "", "")
        if mode == "contextual":
            source, replacement = _ROLES.infer(instruction, *_load_swap_roles_model())
        if not source.strip() or not replacement.strip() or source.strip() == replacement.strip():
            raise ValueError("Check the two roles in manual mode (source and replacement must be non-empty and differ).")
        prompt = _ROLES.instruction(source.strip(), replacement.strip())
        print(f"[TARA-H3 SwapRoles] {source!r} -> {replacement!r}", flush=True)
        return (prompt, source, replacement)


def _video_key(images: torch.Tensor, tag: str) -> str:
    h = hashlib.sha256()
    h.update(tag.encode("utf-8"))
    h.update(str(tuple(images.shape)).encode("utf-8"))
    step = max(1, len(images) // 16)
    h.update(images[::step, ::16, ::16, :3].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:24]


def _preview(where: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    T = int(where.shape[0])
    idx = [_WHERE.latent_to_pixel_frame(t, len(images)) for t in range(T)]
    fr = images[idx][..., :3].detach().cpu().float()
    m = F.interpolate(where[:, None], size=fr.shape[1:3], mode="nearest")[:, 0, ..., None]
    return (fr * (0.22 + 0.78 * m) + torch.tensor([0.0, 0.35, 0.12]) * m * 0.5).clamp(0.0, 1.0)


class LFH3VJepa2WhereMap:
    """Builds an H3-aligned TARA_WHERE map (T, H//32, W//32) using open-vocabulary OWLv2
    + V-JEPA 2 (layers 10-14) with shot-aware hysteresis, portrait silhouette refinement,
    and RGB-histogram macro close-up recovery.
    """

    DESCRIPTION = (
        "100% native ComfyUI open-vocabulary tracker (OWLv2 + V-JEPA 2 layers 10-14, zero transformers dependency). "
        "Outputs an H3-aligned TARA_WHERE mask where 1 = target to swap and 0 = untouched scene.\n\n"
        "Tips:\n"
        "• Plug 'preview' into PreviewImage to verify the green swap mask.\n"
        "• If tracking misses a turning person or small object: lower owl_threshold (0.18-0.22) or use owlv2-large.\n"
        "• If tracking leaks onto unrelated objects: raise owl_threshold (0.30-0.40) or sim_threshold (0.62-0.68).\n"
        "• For complex referring expressions ('the cup on the left'), use SuperSAM + H3 Mask -> Where Map."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": (
                    "IMAGE",
                    {
                        "tooltip": "Source video frames from TARAH3FitVideo (already resized to H3's 32px grid and 17n+5 length)."
                    },
                ),
                "where_prompt": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Target object/person name to track (usually wired from H3 Swap Roles 'source').",
                    },
                ),
                "owl_threshold": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.10,
                        "max": 0.80,
                        "step": 0.02,
                        "tooltip": (
                            "OWLv2 detection confidence threshold. Lower (0.16-0.22) if the object is missed on some frames; "
                            "raise (0.30-0.45) if false positives appear in empty/cutaway shots."
                        ),
                    },
                ),
                "sim_threshold": (
                    "FLOAT",
                    {
                        "default": 0.56,
                        "min": 0.30,
                        "max": 0.85,
                        "step": 0.02,
                        "tooltip": (
                            "V-JEPA 2 spatio-temporal cosine similarity threshold used to bridge frames where OWLv2 "
                            "briefly loses sight (e.g. motion blur or back-view). Raise (0.62-0.70) if unrelated shots get bridged; "
                            "lower (0.48-0.52) if tracking drops mid-shot."
                        ),
                    },
                ),
                "margin": (
                    "INT",
                    {
                        "default": 1,
                        "min": 0,
                        "max": 4,
                        "tooltip": (
                            "Spatial dilation in 32px H3 tokens around the detected box. Default 1 gives room for "
                            "slightly wider replacements (e.g. phone -> book). Set 0 if nearby hands or background get touched; "
                            "set 2 if the new object is much larger than the original."
                        ),
                    },
                ),
            },
            "optional": {
                "frame_level": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "When True, expands every active frame's mask to 100% of the frame (temporal-only mask). "
                            "Keep False for clean localized swaps; only enable for full-scene restyling on active shots."
                        ),
                    },
                ),
                "owl_model": (
                    _OWL_MODELS,
                    {
                        "default": _OWL_MODELS[0],
                        "tooltip": (
                            "OWLv2 detector variant (auto-downloaded to ComfyUI/models/detection/owlv2/). "
                            "'large-patch14' (default): strongest on people, back-views, and hard angles. "
                            "'base-patch16': ~2.5x faster for clear/simple objects."
                        ),
                    },
                ),
                "use_predictor_occlusion": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Optional V-JEPA 2 12-layer Predictor pass (OFF by default, zero extra downloads). "
                            "Enable when the target disappears behind hands, walls, or another person for long occlusions: "
                            "the Predictor forecasts latent object features across hidden frames from visible context."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("TARA_WHERE", "IMAGE", "STRING")
    RETURN_NAMES = ("where", "preview", "info")
    FUNCTION = "build"
    CATEGORY = "TARA-H3/Universal Swap"

    def build(
        self,
        images,
        where_prompt,
        owl_threshold=0.25,
        sim_threshold=0.56,
        margin=1,
        frame_level=False,
        owl_model="google/owlv2-large-patch14-ensemble",
        use_predictor_occlusion=False,
    ):
        n, H_px, W_px = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        T = _WHERE.latent_of(n - 1) + 1
        h, w = H_px // 32, W_px // 32
        thw = (T, h, w)

        pil_frames = None
        vkey = _video_key(images, _WHERE.DEFAULT_VJEPA2_ID)
        feats = _VJEPA_CACHE.get(vkey)
        if feats is None:
            pil_frames = _WHERE.to_pil_frames(images)
            feats = _WHERE.extract_vjepa2_features(pil_frames, model_id=_WHERE.DEFAULT_VJEPA2_ID)
            _VJEPA_CACHE[vkey] = feats

        model_id = str(owl_model or _WHERE.DEFAULT_OWLV2_ID)
        okey = _video_key(images, f"{model_id}:{where_prompt.strip().lower()}:{thw}")
        cached_owl = _OWL_CACHE.get(okey)
        if cached_owl is None:
            if pil_frames is None:
                pil_frames = _WHERE.to_pil_frames(images)
            cached_owl = _WHERE.detect_owlv2_latent_grid(
                pil_frames,
                where_prompt,
                thw,
                model_id=model_id,
                threshold=min(0.18, float(owl_threshold)),
            )
            _OWL_CACHE[okey] = cached_owl
        owl_map, owl_scores = cached_owl

        if pil_frames is None:
            pil_frames = _WHERE.to_pil_frames(images)
        shot_ids = _WHERE.detect_latent_shot_ids(pil_frames, T)

        where, _, stats = _WHERE.fuse_owlv2_vjepa2_where_map(
            owl_map,
            owl_scores,
            feats,
            thw,
            n,
            owl_threshold=owl_threshold,
            sim_threshold=sim_threshold,
            margin=margin,
            shot_ids=shot_ids,
            pil_frames=pil_frames,
        )
        pred_recovered = 0
        if use_predictor_occlusion:
            where, pred_recovered = _WHERE.refine_occlusions_with_predictor(
                pil_frames,
                where,
                model_id=_WHERE.DEFAULT_VJEPA2_ID,
            )
            if pred_recovered > 0:
                stats["active_frames"] = int(where.reshape(T, -1).any(dim=1).sum().item())
                stats["coverage_pct"] = round(float(where.mean().item() * 100.0), 2)
                stats["jepa_bridged_frames"] = int(stats["jepa_bridged_frames"]) + pred_recovered
        if frame_level:
            active_t = where.reshape(T, -1).any(dim=1).float().view(T, 1, 1)
            where = active_t.expand_as(where).clone()
            stats["coverage_pct"] = round(float(where.mean().item() * 100.0), 2)
        info = (
            f"OWLv2+V-JEPA2 where map ({thw}): {stats['coverage_pct']:.1f}% tokens "
            f"({stats['active_frames']}/{stats['total_frames']} latent frames, "
            f"owl={stats['owl_frames']}, jepa_bridged={stats['jepa_bridged_frames']}"
            f"{f', pred_occ={pred_recovered}' if use_predictor_occlusion else ''}, "
            f"sim_max={stats['sim_max']:.2f})"
        )
        print(f"[TARA-H3 WhereMap] {info}", flush=True)
        return (where, _preview(where, images), info)


class LFH3MaskToWhereMap:
    """Drop-in bridge: converts ANY ComfyUI MASK (N, H, W) — e.g. from SuperSAM
    (Molmo3-4B + SAM 3.1) or SAM 3 — into an H3-aligned TARA_WHERE map (T, H//32, W//32)
    using H3's exact (1, 4, 4, 4, 4) VAE temporal stride.
    """

    DESCRIPTION = (
        "Converts any standard ComfyUI MASK (SuperSAM, SAM 3, Molmo, hand-drawn, or inverted background mask) "
        "into H3's exact (1, 4, 4, 4, 4) VAE latent grid (TARA_WHERE).\n\n"
        "Tips:\n"
        "• Keep margin = 0 for tight pixel-accurate SAM boundaries.\n"
        "• Increase margin to 1 if the replacement object is larger than the original mask.\n"
        "• Invert the input MASK (InvertMask) to swap the background while keeping the foreground 100% intact."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": (
                    "MASK",
                    {
                        "tooltip": (
                            "Any ComfyUI MASK (N, H, W), e.g. from SuperSAM, SAM 3, or InvertMask for background swaps."
                        ),
                    },
                ),
                "images": (
                    "IMAGE",
                    {
                        "tooltip": "Source video frames from TARAH3FitVideo (used to match exact H3 latent grid dimensions and build the preview)."
                    },
                ),
                "threshold": (
                    "FLOAT",
                    {
                        "default": 0.20,
                        "min": 0.01,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": (
                            "Minimum average mask coverage inside each 32x32px H3 token to mark it active. "
                            "Lower (0.05-0.15) to capture thin edges/handles; raise (0.35-0.50) to keep boundaries stricter."
                        ),
                    },
                ),
                "margin": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 4,
                        "tooltip": (
                            "Extra dilation in 32px H3 tokens around the mask. Keep 0 for pixel-accurate SAM masks; "
                            "set 1 if the new object needs extra room or edges of the old object still peek through."
                        ),
                    },
                ),
            },
            "optional": {
                "frame_level": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "When True, marks the entire frame active on any frame where the mask is non-empty "
                            "(useful for scene-level edits on specific time spans)."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("TARA_WHERE", "IMAGE", "STRING")
    RETURN_NAMES = ("where", "preview", "info")
    FUNCTION = "convert"
    CATEGORY = "TARA-H3/Universal Swap"

    def convert(self, mask, images, threshold=0.20, margin=0, frame_level=False):
        m = mask.detach().cpu().float()
        if m.ndim == 2:
            m = m.unsqueeze(0)
        n = int(images.shape[0])
        H_px, W_px = int(images.shape[1]), int(images.shape[2])
        T = _WHERE.latent_of(n - 1) + 1
        h, w = H_px // 32, W_px // 32

        if m.shape[0] < n:
            pad = m[-1:].expand(n - m.shape[0], -1, -1)
            m = torch.cat([m, pad], dim=0)
        elif m.shape[0] > n:
            m = m[:n]

        m_grid = F.interpolate(m[:, None], size=(h, w), mode="area")[:, 0]
        where = torch.zeros((T, h, w), dtype=torch.float32)
        for t in range(T):
            f0, f1 = _WHERE.latent_frame_span(t, n)
            span_max = m_grid[f0 : f1 + 1].max(dim=0).values
            bin_m = (span_max >= float(threshold)).float()
            if margin > 0 and bin_m.any():
                kt = bin_m[None, None]
                for _ in range(int(margin)):
                    kt = F.max_pool2d(kt, kernel_size=3, stride=1, padding=1)
                bin_m = (kt[0, 0] > 0.5).float()
            where[t] = bin_m

        if frame_level:
            active_t = where.reshape(T, -1).any(dim=1).float().view(T, 1, 1)
            where = active_t.expand_as(where).clone()

        active_frames = int(where.reshape(T, -1).any(dim=1).sum().item())
        cov_pct = float(where.mean().item() * 100.0)
        info = f"Mask->TARA_WHERE ({(T, h, w)}): {cov_pct:.1f}% tokens ({active_frames}/{T} latent frames)"
        print(f"[TARA-H3 MaskToWhere] {info}", flush=True)
        return (where, _preview(where, images), info)


class LFH3AutoTimedPrompt:
    """Zero-long-prompt formatter: turns (source, replacement) from LFH3SwapRoles
    + active/macro intervals from TARA_WHERE into a clean timed MiniMax-H3 edit prompt.
    """

    DESCRIPTION = (
        "Automatically builds a timed MiniMax-H3 edit prompt from (source, replacement) "
        "and active/inactive/macro spans in TARA_WHERE.\n\n"
        "Tips:\n"
        "• Inactive intervals automatically receive 'Keep the original shot unchanged' so cutaways stay intact.\n"
        "• Make sure num_frames is wired from TARAH3FitVideo 'length' and fps matches your source video."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "where": (
                    "TARA_WHERE",
                    {
                        "tooltip": "H3-aligned tracking map from OWLv2+V-JEPA2 or Mask->Where Bridge."
                    },
                ),
                "source": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Source object/person name from H3 Swap Roles (used to pick character_swap vs object_swap)."
                    },
                ),
                "replacement": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Replacement description from H3 Swap Roles (<Subject 1> from <Picture 1>)."
                    },
                ),
                "num_frames": (
                    "INT",
                    {
                        "default": 141,
                        "min": 5,
                        "max": 1024,
                        "tooltip": "Total fitted video frame count (wire from TARAH3FitVideo 'length' so timestamps stay exact)."
                    },
                ),
                "fps": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 1.0,
                        "max": 120.0,
                        "tooltip": "Source video frame rate (MiniMax-H3 native rate is 24.0 fps)."
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "build"
    CATEGORY = "TARA-H3/Universal Swap"

    def build(self, where, source, replacement, num_frames=141, fps=24.0):
        src = source.strip().rstrip(".")
        rep = replacement.strip().rstrip(".")
        T = int(where.shape[0])
        per_frame_cov = (where.reshape(T, -1) >= 0.5).float().mean(dim=1).tolist()
        is_person = any(w in _WHERE._PERSON_WORDS for w in src.lower().split())

        states = []
        for cov_t in per_frame_cov:
            if cov_t <= 0.0:
                states.append(0)
            elif not is_person and cov_t >= 0.75:
                states.append(2)
            else:
                states.append(1)

        segs = []
        cur = states[0]
        start_t = 0
        for t in range(1, T):
            if states[t] != cur:
                segs.append((cur, start_t, t - 1))
                cur = states[t]
                start_t = t
        segs.append((cur, start_t, T - 1))

        lines = []
        for st, t0, t1 in segs:
            f0 = _WHERE.latent_frame_span(t0, num_frames)[0]
            f1 = _WHERE.latent_frame_span(t1, num_frames)[1] + 1
            s0, s1 = f0 / fps, min(num_frames, f1) / fps
            if st == 0:
                lines.append(
                    f"[{s0:.2f}s - {s1:.2f}s] Keep the original shot unchanged. "
                    "Do not add any new object or person."
                )
            elif is_person:
                lines.append(
                    f"[{s0:.2f}s - {s1:.2f}s] Replace only the visible {src} with <Subject 1>, "
                    "preserving exact facial expressions, eyebrow and mouth movements, gaze, pose, gestures, framing and camera motion."
                )
            elif st == 2:
                lines.append(
                    f"[{s0:.2f}s - {s1:.2f}s] Extreme macro close-up of <Subject 1>, "
                    f"matching the exact camera pan, zoom, cuts and lighting of <Video 1>. No original {src} or text remains."
                )
            else:
                lines.append(
                    f"[{s0:.2f}s - {s1:.2f}s] Replace every visible {src} with <Subject 1>, "
                    f"adapting shape and size naturally to <Subject 1> while matching position, lighting and camera motion. No original {src} remains."
                )

        if is_person:
            prompt = (
                "character_swap:\n"
                "subject_definitions:\n"
                "<Video 1> supplies every shot, movement, background and transition.\n"
                f"<Subject 1> is the {rep} from <Picture 1>.\n"
                "summary:\n"
                f"Replace the {src} in <Video 1> with <Subject 1> only where the {src} is visible. "
                "Preserve everything else in <Video 1> unchanged: the scene, background, lighting, held objects, text and camera cuts. "
                "Never copy the background or setting of <Picture 1>.\n"
                "detailed_description:\n" + "\n".join(lines)
            )
        else:
            prompt = (
                "subject_definitions:\n"
                "<Video 1> supplies every shot, movement, background and transition.\n"
                f"<Subject 1> is the {rep} from <Picture 1>.\n"
                "summary:\n"
                f"Replace the {src} in <Video 1> with <Subject 1> only where the {src} is visible. "
                "Preserve everything else in <Video 1> unchanged: the scene, background, lighting, framing, text and camera cuts. "
                "Never copy the background or setting of <Picture 1>.\n"
                "detailed_description:\n" + "\n".join(lines)
            )
        print(f"[TARA-H3 AutoTimedPrompt] {len(segs)} segments for '{src}' -> '{rep}'", flush=True)
        return (prompt,)


class _StepCounter:
    def __init__(self):
        self.t, self.n = None, -1

    def __call__(self, args):
        t = float(args["timestep"].flatten()[0])
        if self.t is None or t > self.t + 1e-6:
            self.n = -1
        if self.t is None or abs(t - self.t) > 1e-6:
            self.n += 1
        self.t = t
        return self.n


_MASS_ST = {"ctrl": None}


def _match_video_tokens(ref_norm: torch.Tensor, shape) -> torch.Tensor:
    """<Video 1> tokens [C, T, h, w] resampled to the generated video's token grid (T, h, w).

    The guide video may be encoded at another resolution (or length) than the video being generated, e.g. a
    608x448 guide for an 832x608 output; the closed loop compares them token by token, so the guide's tokens
    are interpolated onto the output grid and normalized again."""
    shape = tuple(int(x) for x in shape)
    if tuple(ref_norm.shape[1:]) == shape:
        return ref_norm
    out = F.interpolate(ref_norm[None].float(), size=shape, mode="trilinear", align_corners=False)[0]
    return F.normalize(out, dim=0, eps=1e-6)


def _install_local_mass():
    from . import minimax_h3_temporal_fast as fast

    if getattr(fast, "_lf_local_mass", False):
        return
    previous = fast.attention

    def attention(q, k, v, plan, flash=fast.flash_with_lse, **kw):
        c = _MASS_ST["ctrl"]
        if c is None or not c["on"]:
            return previous(q, k, v, plan, flash=flash, **kw)
        idx = c["block"]
        c["block"] += 1
        if not (c["first_block"] <= idx <= c["last_block"]):
            return previous(q, k, v, plan, flash=flash, **kw)
        w = c["w"].to(k.device, torch.float32)
        if w.numel() != plan.target_stop - plan.target_start:
            raise RuntimeError(
                f"LocalMass where has {w.numel()} tokens, expected {plan.target_stop - plan.target_start}"
            )
        old_ml = getattr(plan, "mass_log", 0.0)
        old_preserve = getattr(plan, "preserve_mass", False)
        base_ml = float(old_ml) if not torch.is_tensor(old_ml) else old_ml.to(k.device, torch.float32)
        dl = c["delta_log"]
        if torch.is_tensor(dl):
            dl = dl.to(k.device, torch.float32)
        w_soft = c.get("w_soft", (w >= 0.5).float()).to(k.device, torch.float32)
        local_ml = base_ml + w_soft * dl
        plan.mass_log = local_ml
        plan.preserve_mass = True
        k_keep = float(c.get("kv_key", 1.0))
        v_keep = float(c.get("kv_val", 1.0))
        v_blur_k = int(c.get("v_blur_k", 0))
        kv_b0 = int(c.get("kv_b0", 24))
        kv_b1 = int(c.get("kv_b1", 40))
        k0, v0 = k, v
        kv_softened = False
        # Appearance-block filter on <Video 1> inside where == 1:
        #   - Stage 1 (default): gentle local spatial V-blur (K=1.0 untouched) in late blocks (24..40),
        #     preserving exact eyebrows/lip closure/gaze while loosening <Video 1> identity texture.
        #   - Stage 2 (JEPA-escalated ONLY when step 0 is still stuck on <Video 1> with healthy motion):
        #     stronger per-frame K/V softening in blocks (16..38) to break stubborn HD identity locks.
        if (k_keep < 0.999 or v_keep < 0.999) and (kv_b0 <= idx <= kv_b1) and bool((w >= 0.5).any().item()):
            sa, sb = plan.source_start, plan.source_stop
            if sb - sa == w.numel():
                if k_keep < 0.999:
                    k = k.clone()
                if v_keep < 0.999:
                    v = v.clone()
                w3_shape = c.get("w3_shape")
                if k_keep >= 0.999 and v_blur_k >= 3 and w3_shape is not None and (w3_shape[0] * w3_shape[1] * w3_shape[2] == w.numel()):
                    T_f, h_f, w_f = w3_shape
                    B_q, H_q, _, D_q = v0.shape
                    vs = v0[:, :, sa:sb].reshape(B_q * H_q * T_f, h_f, w_f, D_q).permute(0, 3, 1, 2)
                    m_hw = (w >= 0.5).to(v0.dtype).view(1, 1, T_f, h_f, w_f).expand(B_q, H_q, T_f, h_f, w_f).reshape(B_q * H_q * T_f, 1, h_f, w_f)
                    pad = v_blur_k // 2
                    num = F.avg_pool2d(vs * m_hw, kernel_size=v_blur_k, stride=1, padding=pad)
                    den = F.avg_pool2d(m_hw, kernel_size=v_blur_k, stride=1, padding=pad).clamp(min=1e-4)
                    v_local = num / den
                    v_out = vs + (1.0 - v_keep) * m_hw * (v_local - vs)
                    v[:, :, sa:sb] = v_out.permute(0, 2, 3, 1).reshape_as(v0[:, :, sa:sb])
                else:
                    T_f, R_f = plan.frames, plan.source_frame_rows
                    if T_f * R_f == w.numel():
                        m_w = (w >= 0.5).float().view(1, 1, T_f, R_f, 1)
                        m_blend = w_soft.clamp(0.0, 1.0).view(1, 1, T_f, R_f, 1)
                        denom = m_w.sum(dim=3, keepdim=True).clamp(min=1.0)
                        if k_keep < 0.999:
                            ks = k0[:, :, sa:sb].float().view(k0.shape[0], k0.shape[1], T_f, R_f, -1)
                            k_mean = (ks * m_w).sum(dim=3, keepdim=True) / denom
                            k[:, :, sa:sb] = (ks + (1.0 - k_keep) * m_blend * (k_mean - ks)).reshape_as(k0[:, :, sa:sb]).to(k.dtype)
                        if v_keep < 0.999:
                            vs = v0[:, :, sa:sb].float().view(v0.shape[0], v0.shape[1], T_f, R_f, -1)
                            v_mean = (vs * m_w).sum(dim=3, keepdim=True) / denom
                            v[:, :, sa:sb] = (vs + (1.0 - v_keep) * m_blend * (v_mean - vs)).reshape_as(v0[:, :, sa:sb]).to(v.dtype)
                    else:
                        m_w = (w >= 0.5).float().view(1, 1, -1, 1)
                        denom = m_w.sum(dim=2, keepdim=True).clamp(min=1.0)
                        if k_keep < 0.999:
                            ks = k0[:, :, sa:sb].float()
                            k_mean = (ks * m_w).sum(dim=2, keepdim=True) / denom
                            k[:, :, sa:sb] = (ks + (1.0 - k_keep) * m_w * (k_mean - ks)).to(k.dtype)
                        if v_keep < 0.999:
                            vs = v0[:, :, sa:sb].float()
                            v_mean = (vs * m_w).sum(dim=2, keepdim=True) / denom
                            v[:, :, sa:sb] = (vs + (1.0 - v_keep) * m_w * (v_mean - vs)).to(v.dtype)
                kv_softened = True
        biases = list(kw.get("reference_biases") or [])
        pb = c.get("pic_boost", 0.0)
        if c.get("img_spans"):
            if torch.is_tensor(pb):
                gain = w_soft * pb.to(k.device, torch.float32)
                for ia, ib in c["img_spans"]:
                    biases.append((ia, ib, gain))
            elif float(pb) > 0.0:
                gain = w_soft * float(pb)
                for ia, ib in c["img_spans"]:
                    biases.append((ia, ib, gain))
        if c.get("text_boost", 0.0) > 0.0 and c.get("text_span") is not None:
            ta_txt, tb_txt = c["text_span"]
            t_gain = torch.where(
                w >= 0.5,
                torch.tensor(c["text_boost"], device=k.device, dtype=torch.float32),
                torch.tensor(0.0, device=k.device, dtype=torch.float32),
            )
            biases.append((ta_txt, tb_txt, t_gain))
        if biases:
            kw = {**kw, "reference_biases": biases}
        if c.get("ref_key_masks"):
            existing = list(kw.get("ref_key_masks") or [])
            existing.extend(c["ref_key_masks"])
            kw = {**kw, "ref_key_masks": existing}
        c["calls"] += 1
        try:
            out = previous(q, k, v, plan, flash=flash, **kw)
            if kv_softened:
                ta, tb = plan.target_start, plan.target_stop
                for r_lo, r_hi in ((0, ta), (tb, q.shape[2])):
                    if r_hi > r_lo:
                        out[:, :, r_lo:r_hi] = flash(q[:, :, r_lo:r_hi].contiguous(), k0, v0)[0]
            return out
        finally:
            plan.mass_log = old_ml
            plan.preserve_mass = old_preserve

    fast.attention = attention
    fast._lf_local_mass = True


class LFH3LocalMassControl:
    """Exact per-token TARA reference mass control with automatic area/subject scaling
    and automatic structure guidance for large subjects & close-up faces:
      - Outside where==0: mass_log = 0.0 (bit-for-bit identical to native H3 + TARA).
      - Inside where==1: scales <Video 1> attention mass by inside_mass (auto-adapted
        when auto_scale=True, or strictly manual when auto_scale=False).
    """

    DESCRIPTION = (
        "Forces localized editing inside TARA_WHERE == 1 while keeping TARA_WHERE == 0 bit-for-bit native H3. "
        "Works for object/character swaps, virtual try-on, background replacement (with InvertMask), "
        "video inpainting, and localized VFX.\n\n"
        "Troubleshooting:\n"
        "• Original object/logo still visible -> lower inside_mass (0.02-0.05) and set steps = '0-5'.\n"
        "• Purple/neon color halo on high-contrast product edges -> set structure_guidance = 1.0.\n"
        "• Close-up face not following eyebrows/mouth -> set auto_scale = False, inside_mass = 0.55-0.65, "
        "steps = '0-1', structure_guidance = 1.65.\n"
        "• Reference details (<Picture 1>) too weak inside mask -> raise pic_boost (0.5-2.0)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {
                        "tooltip": "Model patched by TARAH3TemporalAlignment."
                    },
                ),
                "where": (
                    "TARA_WHERE",
                    {
                        "tooltip": "H3-aligned binary mask (1 = edit/swap region, 0 = bit-for-bit preserved original video)."
                    },
                ),
                "inside_mass": (
                    "FLOAT",
                    {
                        "default": 0.15,
                        "min": 0.01,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": (
                            "How strongly tokens inside the mask attend to <Video 1> (1.0 = unchanged, lower = stronger rewrite). "
                            "Tip: 0.02-0.05 erases stubborn logos/labels or removes objects; 0.50-0.65 preserves facial expressions "
                            "and body pose while swapping identity. Ignored/adapted when auto_scale = True."
                        ),
                    },
                ),
                "steps": (
                    "STRING",
                    {
                        "default": "0-3",
                        "tooltip": (
                            "Zero-indexed denoising step range (e.g. '0-1', '0-3', '0-5' for 6-step Flex LoRA). "
                            "Tip: Use '0-5' if original logos/colors bleed back in on late steps; use '0-1' for faces/people "
                            "so late steps lock fine motion and expressions."
                        ),
                    },
                ),
                "first_block": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 49,
                        "tooltip": "First DiT transformer block (0..49) where local mass control applies. Keep 0 for full control."
                    },
                ),
                "last_block": (
                    "INT",
                    {
                        "default": 49,
                        "min": 0,
                        "max": 49,
                        "tooltip": "Last DiT transformer block (0..49) where local mass control applies. Keep 49 for full control."
                    },
                ),
            },
            "optional": {
                "auto_scale": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Automatically adapts inside_mass, steps, and structure_guidance from mask area and subject type: "
                            "small/medium objects & macro shots -> 0.02 across steps 0-5; "
                            "large subjects -> 0.55-0.65 on steps 0-1 (plus auto structure_guidance 1.65 for people/faces only). "
                            "Set False to control inside_mass, steps, and structure_guidance manually."
                        ),
                    },
                ),
                "structure_guidance": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 1.0,
                        "max": 3.0,
                        "step": 0.05,
                        "tooltip": (
                            "CFG-style guidance reinforcing <Video 1> geometry/motion (1.0 = off). "
                            "Tip: 1.50-1.75 locks eyebrows, mouth micro-expressions, and hands on close-up portraits. "
                            "Keep at 1.0 for high-contrast products/cans/logos to avoid purple/neon edge halos."
                        ),
                    },
                ),
                "sg_sigma_min": (
                    "FLOAT",
                    {
                        "default": 0.30,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": (
                            "Minimum noise sigma where structure_guidance is active (0.30 = early structure steps only). "
                            "Raise (0.45-0.60) if structure guidance causes over-saturation on late steps."
                        ),
                    },
                ),
                "source": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": (
                            "Source subject name from H3 Swap Roles. Used by auto_scale to distinguish people/faces "
                            "(which benefit from auto structure_guidance) from products/objects."
                        ),
                    },
                ),
                "pic_boost": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 6.0,
                        "step": 0.25,
                        "tooltip": (
                            "Extra positive attention bias toward <Picture 1> ONLY inside where == 1 (0.0 = native). "
                            "Tip: Raise to 0.5-2.0 if the replacement looks too generic and isn't pulling enough detail "
                            "from <Picture 1>; lower if <Picture 1>'s lighting/backdrop leaks inside the mask."
                        ),
                    },
                ),
                "adaptive_feedback": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Closed-loop latent self-correction (<0.5 ms on GPU, zero VAE decode): after each denoising step, "
                            "compares predicted x0_pred against <Video 1> inside vs outside the mask. If any frame still clings "
                            "to the original object (high cos_in/cos_out), automatically drops its local mass to 0.02 on the next step "
                            "while keeping already-swapped frames smooth."
                        ),
                    },
                ),
                "mask_ref_bg": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Automatically detects border-connected studio backdrop tokens inside <Picture 1> "
                            "and excludes them from DiT attention. Great for isolated products/cans on a solid backdrop; "
                            "keep False for portraits wearing white/light clothes on a white background so clothes are never clipped."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "TARA-H3/Universal Swap"

    def apply(
        self,
        model,
        where,
        inside_mass,
        steps,
        first_block,
        last_block,
        auto_scale=True,
        structure_guidance=1.0,
        sg_sigma_min=0.30,
        source="",
        pic_boost=0.0,
        adaptive_feedback=True,
        mask_ref_bg=False,
    ):
        _install_local_mass()
        rng = lambda x: tuple(int(y) for y in x.replace(" ", "").split("-")) if "-" in x else (int(x),) * 2
        lo, hi = rng(steps)

        w3 = where.detach().float()
        if w3.ndim == 3:
            per_frame_cov = (w3 >= 0.5).float().mean(dim=(1, 2))
            active_frames = per_frame_cov > 0
            cov = float(per_frame_cov[active_frames].mean().item()) if bool(active_frames.any()) else 0.0
        else:
            per_frame_cov = None
            cov = float((w3 >= 0.5).float().mean().item())

        src_clean = (source or "").strip().lower()
        is_person = True if not src_clean else any(tok in _WHERE._PERSON_WORDS for tok in src_clean.split())
        has_macro_frames = bool(per_frame_cov is not None and bool((per_frame_cov >= 0.75).any()))
        is_large_hero = is_person or (cov >= 0.45 and not has_macro_frames)

        eff_mass = float(inside_mass)
        eff_hi = hi
        eff_sg = float(structure_guidance)
        if auto_scale and not is_large_hero:
            eff_mass = min(eff_mass, 0.02)
            eff_hi = max(hi, 5)
        elif auto_scale and is_large_hero and cov > 0.30 and eff_mass < 0.65:
            t_cov = min(1.0, max(0.0, (cov - 0.30) / 0.25))
            eff_mass = round(eff_mass + t_cov * (0.65 - eff_mass), 3)
            if cov >= 0.45:
                eff_hi = min(hi, lo + 1)
        sg_cov_thr = 0.35 if src_clean else 0.45
        if auto_scale and is_person and cov >= sg_cov_thr and eff_sg <= 1.001:
            eff_sg = 1.65

        w = where.flatten().float()
        w3_shape = tuple(int(x) for x in w3.shape) if w3.ndim == 3 else None
        # Feathered 2-ring soft attention halo ONLY for non-person objects (t >= 1, non-macro),
        # breaking the tight-mask silhouette prison for shape-changing swaps (e.g. phone -> pistol)
        # while keeping t=0 (isolated image latent) and people/faces strictly binary.
        if not is_large_hero and w3.ndim == 3 and bool((w3 >= 0.5).any().item()):
            core = (w3 >= 0.5).float()[:, None]
            dil1 = F.max_pool2d(core, kernel_size=3, stride=1, padding=1)
            ring1 = (dil1 - core).clamp(min=0.0)
            dil2 = F.max_pool2d(dil1, kernel_size=3, stride=1, padding=1)
            ring2 = (dil2 - dil1).clamp(min=0.0)
            allow_halo = (per_frame_cov > 0.0) & (per_frame_cov < 0.70)
            if allow_halo.numel() > 0:
                allow_halo[0] = False
            ah = allow_halo.float().view(-1, 1, 1, 1)
            w_soft = (core + ah * (0.55 * ring1 + 0.20 * ring2))[:, 0].reshape(-1)
        else:
            w_soft = (w >= 0.5).float()
        n_vid_tokens = int(w.numel())
        n_frames_lat = int(w3_shape[0]) if w3_shape is not None else 42
        token_scale = 1.0
        auto_kv_key = 1.0
        auto_kv_val = 1.0
        auto_v_blur_k = 0
        auto_text_boost = 0.0
        if auto_scale and n_frames_lat > 44:
            # Temporal duration scaling (e.g. 10-15s clips with 72+ latent frames):
            # normalize eff_mass by frame count so long videos keep the same <Video 1> vs
            # <Picture 1> attention ratio as 6s (42 latent frames) WITHOUT over-crushing
            # short 0.50MP+ HD close-ups into static I2V mode.
            token_scale = 42.0 / float(n_frames_lat)
            eff_mass = max(0.02, round(eff_mass * token_scale, 4))
        if auto_scale and is_large_hero and cov >= 0.35:
            # Stage 1: gentle 3x3 local spatial V-blur in late appearance blocks (24..40),
            # keeping early/mid geometry & expression blocks (0..23) and post-RoPE K 100% sharp.
            auto_v_blur_k = 3
            auto_kv_val = 0.70
        delta_log_scalar = math.log(max(1e-4, eff_mass))
        is_mixed_action_hero = bool(
            auto_scale
            and is_large_hero
            and per_frame_cov is not None
            and eff_mass > 0.15
            and bool(active_frames.any())
            and float(per_frame_cov[active_frames].max().item()) >= 0.50
            and float(per_frame_cov[active_frames].min().item()) <= 0.25
        )
        if auto_scale and not is_large_hero and has_macro_frames and per_frame_cov is not None:
            is_macro_t = (per_frame_cov >= 0.75).view(-1, 1, 1).expand_as(w3).reshape(-1)
            dl_early = torch.where(is_macro_t, torch.tensor(math.log(0.02)), torch.tensor(delta_log_scalar))
            dl_late = torch.where(is_macro_t, torch.tensor(math.log(0.02)), torch.tensor(delta_log_scalar))
        elif is_mixed_action_hero:
            # Per-frame area scaling for mixed close-up + wide/action clips (e.g. backflips):
            # keep gentle eff_mass on true close-up frames (cov >= 0.55) while dropping to
            # strong suppression (0.04) across all wide/mid-air action frames (cov <= 0.40)
            # so the swapped character never reverts mid-flip!
            wide_mass = max(0.02, min(float(inside_mass), 0.04) * token_scale)
            t_f = ((per_frame_cov - 0.40) / 0.15).clamp(0.0, 1.0)
            per_frame_mass = wide_mass + t_f * (eff_mass - wide_mass)
            per_frame_dl = torch.log(per_frame_mass.clamp(min=1e-4)).view(-1, 1, 1).expand_as(w3).reshape(-1)
            dl_early = per_frame_dl
            dl_late = per_frame_dl
            # Extend action suppression through step 4 and soften V more strongly on action frames
            eff_hi = max(eff_hi, 4)
            auto_v_blur_k = 3
            auto_kv_val = 0.45
        else:
            dl_early = delta_log_scalar
            dl_late = delta_log_scalar

        m = model.clone()
        prev = m.model_options.get("model_function_wrapper")
        tara_marker = next(
            (v for _, v in m.model_options.items() if isinstance(v, dict) and "structure_guidance" in v),
            None,
        )
        tara_sg_active = bool(tara_marker and float(tara_marker.get("structure_guidance", 1.0)) > 1.0)
        video_index = int(tara_marker.get("video_index", 1)) if tara_marker else 1
        step = _StepCounter()
        layout_cache = {}
        free_cache = {}
        fb_state = {
            "ref_norm": None,
            "dl_override": None,
            "pb_override": None,
            "override_on": False,
            "ref_key_masks": None,
            "slow_schedule": False,
            "s0": None,
            "hd_kv_active": False,
        }

        def _compute_ref_image_fg_mask(img_latent, h_i: int, w_i: int) -> torch.Tensor | None:
            """Border-connected background suppression in <Picture 1> latent space (<0.5 ms).
            Returns boolean [h_i * w_i] where True = foreground object token to keep.
            """
            if not torch.is_tensor(img_latent) or img_latent.ndim != 5 or h_i < 4 or w_i < 4:
                return None
            # [1, C, 1, 2*h_i, 2*w_i] -> [C, h_i, w_i]
            z = F.avg_pool2d(img_latent[0, :, 0].float(), kernel_size=2, stride=2)
            if z.shape[1] != h_i or z.shape[2] != w_i:
                z = F.interpolate(z.unsqueeze(0), size=(h_i, w_i), mode="area")[0]
            zn = F.normalize(z, dim=0, eps=1e-6)  # [C, h_i, w_i]
            corners = torch.stack([zn[:, 0, 0], zn[:, 0, -1], zn[:, -1, 0], zn[:, -1, -1]], dim=0)  # [4, C]
            bg_proto = F.normalize(corners.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)[0]  # [C]
            coherence = float((corners @ bg_proto).mean().item())
            if coherence < 0.55:
                return None
            sim = (zn * bg_proto[:, None, None]).sum(dim=0).cpu()  # [h_i, w_i]
            cand = (sim >= 0.72).tolist()
            # Flood-fill from outer border so interior white logos/labels are NEVER dropped
            bg = [[False] * w_i for _ in range(h_i)]
            stack = []
            for y in range(h_i):
                for x in (0, w_i - 1):
                    if cand[y][x] and not bg[y][x]:
                        bg[y][x] = True
                        stack.append((y, x))
            for x in range(w_i):
                for y in (0, h_i - 1):
                    if cand[y][x] and not bg[y][x]:
                        bg[y][x] = True
                        stack.append((y, x))
            while stack:
                cy, cx = stack.pop()
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h_i and 0 <= nx < w_i and cand[ny][nx] and not bg[ny][nx]:
                        bg[ny][nx] = True
                        stack.append((ny, nx))
            bg_t = torch.tensor(bg, dtype=torch.bool).reshape(-1)
            bg_frac = float(bg_t.float().mean().item())
            if bg_frac < 0.08 or bg_frac > 0.85:
                return None
            return ~bg_t

        def _extract_video_tokens(z_tensor):
            if hasattr(z_tensor, "unbind") and not torch.is_tensor(z_tensor):
                z_tensor = z_tensor.unbind()[0]
            elif hasattr(z_tensor, "tensors"):
                z_tensor = z_tensor.tensors[0]
            elif torch.is_tensor(z_tensor) and z_tensor.ndim < 5:
                latent_shapes = getattr(getattr(m, "model", None), "latent_shapes", None)
                if latent_shapes and len(latent_shapes) > 1:
                    try:
                        import comfy.utils  # type: ignore

                        z_tensor = comfy.utils.unpack_latents(z_tensor, latent_shapes)[0]
                    except Exception:
                        return None
            if not torch.is_tensor(z_tensor) or z_tensor.ndim != 5:
                return None
            # [B, C, T, 2*h, 2*w] -> [C, T, h, w] normalized along channel dim
            pooled = F.avg_pool3d(z_tensor[:1].float(), kernel_size=(1, 2, 2), stride=(1, 2, 2))[0]
            return F.normalize(pooled, dim=0, eps=1e-6)

        def wrapper(fn, args):
            n = step(args)
            sigma = float(args["timestep"].flatten()[0])
            from .h3_jepa_guider import JEPA_CLOSED_LOOP_STATE

            is_step0_retry = bool(n == 0 and JEPA_CLOSED_LOOP_STATE.get("retry_step0_kv", False))
            if n == 0 and not is_step0_retry:
                fb_state["ref_norm"] = None
                fb_state["dl_override"] = None
                fb_state["pb_override"] = None
                fb_state["override_on"] = False
                fb_state["ref_key_masks"] = None
                fb_state["slow_schedule"] = False
                fb_state["s0"] = sigma
                fb_state["hd_kv_active"] = False
                JEPA_CLOSED_LOOP_STATE["active"] = False
                JEPA_CLOSED_LOOP_STATE["dl_per_token"] = None
                JEPA_CLOSED_LOOP_STATE["seen"] = False
                JEPA_CLOSED_LOOP_STATE["mean_in"] = 0.0
                JEPA_CLOSED_LOOP_STATE["mean_out"] = 0.0
                JEPA_CLOSED_LOOP_STATE["motion"] = 0.0
                JEPA_CLOSED_LOOP_STATE["n_stuck"] = 0
                JEPA_CLOSED_LOOP_STATE["retry_step0_kv"] = False
            elif is_step0_retry:
                fb_state["hd_kv_active"] = True
                fb_state["override_on"] = False
                fb_state["dl_override"] = None
                fb_state["pb_override"] = None
            elif n == 1 and auto_scale:
                # Detect multi-step gentle schedules (e.g. DMAD 8-step euler+beta or Base 20-step
                # euler+simple where step 1 sigma is still >= 0.985, vs 6-step Pika Flex lcm at 0.973).
                if sigma >= 0.985:
                    fb_state["slow_schedule"] = True
                    fb_state["hd_kv_active"] = False
                    print(
                        f"[TARA-H3 LocalMass] detected multi-step schedule (step 1 sigma={sigma:.3f}); "
                        f"switching auto_scale to sigma-based gating",
                        flush=True,
                    )

            payload = args["c"].get("minimax_payload") or {}
            if adaptive_feedback and auto_scale and w3.ndim == 3 and fb_state["ref_norm"] is None:
                v_idx = 0
                for ref in payload.get("refs") or []:
                    if ref.get("kind") in ("video", "video_audio") and ref.get("latent") is not None:
                        v_idx += 1
                        if v_idx == video_index:
                            fb_state["ref_norm"] = _extract_video_tokens(ref["latent"])
                            break

            img_spans = []
            lay = payload.get("layout")
            if lay is None and isinstance(payload, dict):
                try:
                    from . import minimax_h3_native_temporal as nt

                    lay = nt.resolve_native_layout(args["c"], payload, layout_cache)
                except RuntimeError:
                    lay = None
            refs = payload.get("refs") or []
            need_img_spans = (
                float(pic_boost) > 0.0
                or bool(fb_state["hd_kv_active"])
                or fb_state["pb_override"] is not None
                or (bool(mask_ref_bg) and fb_state["ref_key_masks"] is None)
            )
            if need_img_spans and lay is not None and refs:
                cursor = next((s[1] for s in lay.segments if s[2] == "text"), 0)
                built_rkm = []
                for ref in refs:
                    kind = ref.get("kind")
                    if kind == "image":
                        h_i, w_i = ref["latent_h"] // 2, ref["latent_w"] // 2
                        rows = h_i * w_i
                        img_spans.append((cursor, cursor + rows))
                        if bool(mask_ref_bg) and fb_state["ref_key_masks"] is None and ref.get("latent") is not None:
                            fg_m = _compute_ref_image_fg_mask(ref["latent"], h_i, w_i)
                            if fg_m is not None:
                                built_rkm.append((cursor, cursor + rows, fg_m))
                                dropped = int((~fg_m).sum().item())
                                print(
                                    f"[TARA-H3 RefBG] <Picture>: suppressed {dropped}/{rows} "
                                    f"border-connected background tokens ({dropped*100.0/rows:.1f}%)",
                                    flush=True,
                                )
                        cursor += rows
                    elif kind == "audio":
                        cursor += 2 * ref["ref_audio_t"]
                    elif kind in ("video", "video_audio"):
                        cursor += 2 * ref.get("ref_audio_t", 0)
                        cursor += ref["latent_t"] * (ref["latent_h"] // 2) * (ref["latent_w"] // 2)
                if bool(mask_ref_bg) and fb_state["ref_key_masks"] is None:
                    fb_state["ref_key_masks"] = built_rkm

            if fb_state["slow_schedule"] and auto_scale:
                step_in_range = (sigma >= 0.88) if is_large_hero else (sigma >= 0.25)
                base_dl = math.log(max(1e-4, min(eff_mass, 0.10))) if is_large_hero else dl_early
                cur_eff_sg = 1.0
            else:
                step_in_range = lo <= n <= eff_hi
                base_dl = dl_early if n <= lo + 2 else dl_late
                cur_eff_sg = eff_sg

            jepa_override = bool(
                JEPA_CLOSED_LOOP_STATE.get("active")
                and JEPA_CLOSED_LOOP_STATE.get("dl_per_token") is not None
            )
            fb_override = bool(fb_state["override_on"] and fb_state["dl_override"] is not None)

            if jepa_override:
                jepa_dl = JEPA_CLOSED_LOOP_STATE["dl_per_token"]
                if is_person:
                    jepa_dl = torch.clamp(jepa_dl, min=math.log(0.10))
                if step_in_range:
                    if torch.is_tensor(base_dl):
                        cur_dl = torch.minimum(base_dl, jepa_dl)
                    else:
                        cur_dl = torch.minimum(torch.tensor(float(base_dl)), jepa_dl)
                else:
                    cur_dl = jepa_dl
                mass_active = True
            elif fb_override:
                cur_dl = fb_state["dl_override"]
                mass_active = True
            else:
                cur_dl = base_dl
                mass_active = step_in_range and (abs(eff_mass - 1.0) > 1e-3 or float(pic_boost) > 0.0)

            is_on = mass_active or bool(fb_state["ref_key_masks"])

            text_span = None
            if lay is not None and auto_text_boost > 0.0:
                text_span = next(((s[0], s[1]) for s in lay.segments if s[2] == "text"), None)

            # Stage 1: gentle 3x3 local spatial V-blur in late blocks (24..40) on step 0..eff_hi.
            # Stage 2 (JEPA Step-0 Retry): if JEPA Guider detected that Step 0 clung to <Video 1>
            # with healthy motion (jepa_in > jepa_out + 0.08 and motion >= 0.15), it re-evaluates
            # Step 0 ONCE with fb_state["hd_kv_active"] = True -> appearance-block K/V softening
            # (blocks 16..38, 0.50/0.43) + normalized HD mass on steps 0-1, breaking stubborn HD
            # identity locks (e.g. Will Smith 0.50MP/1.0MP) without ever touching easy close-ups!
            cur_kv_k = 1.0
            cur_kv_v = 1.0
            cur_v_blur_k = 0
            cur_kv_b0, cur_kv_b1 = 24, 40
            cur_pic_boost = float(pic_boost) if step_in_range else 0.0
            n_spatial = int(w3_shape[1] * w3_shape[2]) if w3_shape is not None else 252
            if auto_scale and not fb_state["slow_schedule"]:
                retry_hi = (lo + 1) if is_large_hero else eff_hi
                if fb_state["hd_kv_active"] and n <= retry_hi and n_spatial > 320:
                    if not is_large_hero:
                        # Non-person HD objects (cans, logos, products): strong geometry + appearance
                        # erasure across blocks 2..44 + Picture boost through eff_hi (gentle step-5 taper).
                        if n >= eff_hi:
                            cur_kv_k = 0.45
                            cur_kv_v = 0.40
                            cur_pic_boost = max(cur_pic_boost, 1.00)
                        else:
                            cur_kv_k = 0.15
                            cur_kv_v = 0.12
                            cur_pic_boost = max(cur_pic_boost, 2.00)
                        cur_kv_b0, cur_kv_b1 = 2, 44
                    elif n_spatial >= 700:
                        # 1.0 MP+ native HD heroes: scale softening & blocks for ~4x spatial tokens
                        cur_kv_k = 0.30
                        cur_kv_v = 0.25
                        cur_kv_b0, cur_kv_b1 = 12, 40
                        cur_pic_boost = max(cur_pic_boost, 0.75)
                    else:
                        # 0.50 MP native HD heroes: proven 1000/10 sweet spot (blocks 16..38)
                        cur_kv_k = 0.50
                        cur_kv_v = 0.43
                        cur_kv_b0, cur_kv_b1 = 16, 38
                    cur_v_blur_k = 0
                    if is_large_hero and n_vid_tokens > 10584:
                        hd_mass = max(0.15, round(eff_mass * (10584.0 / float(n_vid_tokens)), 4))
                        cur_dl = math.log(hd_mass)
                    mass_active = True
                    is_on = True
                    print(
                        f"[TARA-H3 LocalMass] step {n}: JEPA Step-0 Retry appearance softening active "
                        f"(kv={cur_kv_k:.2f}/{cur_kv_v:.2f} blocks {cur_kv_b0}..{cur_kv_b1}, "
                        f"pic_boost={cur_pic_boost:.2f}, large_hero={is_large_hero})",
                        flush=True,
                    )
                elif is_large_hero and step_in_range and auto_kv_val < 0.999:
                    cur_kv_v = auto_kv_val
                    cur_v_blur_k = auto_v_blur_k

            eff_pic_boost = cur_pic_boost
            if not is_large_hero and step_in_range and fb_state["pb_override"] is not None:
                eff_pic_boost = (float(cur_pic_boost) + fb_state["pb_override"]).clamp(max=3.0)

            w_active = w
            w_soft_active = w_soft
            w3_shape_active = w3_shape
            cur_dl_active = cur_dl if mass_active else 0.0
            win_ctx = (args["c"].get("transformer_options") or {}).get("context_window")
            if win_ctx is not None and w3.ndim == 3:
                win_idx = [int(i) for i in win_ctx.index_list]
                if win_idx and max(win_idx) < int(w3.shape[0]):
                    w3_active = w3[win_idx]
                    w_active = w3_active.reshape(-1)
                    if w_soft is not None and w_soft.numel() == w.numel():
                        w_soft_active = w_soft.reshape(w3.shape)[win_idx].reshape(-1)
                    w3_shape_active = tuple(w3_active.shape)
                    if torch.is_tensor(cur_dl_active) and cur_dl_active.numel() == w.numel():
                        cur_dl_active = cur_dl_active.reshape(w3.shape)[win_idx].reshape(-1)

            c = _MASS_ST["ctrl"] = {
                "on": is_on,
                "w": w_active,
                "w_soft": w_soft_active,
                "w3_shape": w3_shape_active,
                "delta_log": cur_dl_active,
                "kv_key": cur_kv_k,
                "kv_val": cur_kv_v,
                "v_blur_k": cur_v_blur_k,
                "kv_b0": cur_kv_b0,
                "kv_b1": cur_kv_b1,
                "pic_boost": eff_pic_boost,
                "img_spans": img_spans,
                "text_boost": auto_text_boost if step_in_range else 0.0,
                "text_span": text_span,
                "ref_key_masks": fb_state["ref_key_masks"] or [],
                "first_block": int(first_block),
                "last_block": int(last_block),
                "block": 0,
                "calls": 0,
            }
            call_args = args
            if is_on:
                to_c = dict(args["c"].get("transformer_options") or {})
                to_c["_tara_local_mass_active"] = True
                call_args = dict(args, c=dict(args["c"], transformer_options=to_c))
            try:
                result = prev(fn, call_args) if prev else fn(call_args["input"], call_args["timestep"], **call_args["c"])
            finally:
                _MASS_ST["ctrl"] = None
                if n == lo:
                    print(
                        f"[TARA-H3 LocalMass] step {n}: calls={c['calls']}, "
                        f"eff_mass={eff_mass} (base={inside_mass}, tok_scale={token_scale:.2f}, "
                        f"v_blur={cur_v_blur_k}x{cur_v_blur_k}@{cur_kv_v:.2f}, txt_boost={auto_text_boost:.2f}, "
                        f"auto_scale={auto_scale}, large_hero={is_large_hero}, cov={cov*100:.1f}%, steps={lo}-{eff_hi}, "
                        f"adaptive_fb={adaptive_feedback}), "
                        f"eff_sg={cur_eff_sg if not tara_sg_active else 1.0} (sigma>={sg_sigma_min}), "
                        f"active_tokens={int((w >= 0.5).sum())}/{w.numel()}",
                        flush=True,
                    )

            if cur_eff_sg > 1.0 and not tara_sg_active and sigma >= float(sg_sigma_min):
                conds = args["c"]
                payload = conds.get("minimax_payload")
                from . import minimax_h3_native_temporal as nt

                native = None
                if isinstance(payload, dict):
                    try:
                        native = nt.resolve_native_layout(conds, payload, layout_cache)
                    except RuntimeError:
                        native = None

                if payload is not None and native is not None:
                    f_key = id(native)
                    f_hit = free_cache.get(f_key)
                    if f_hit is None or f_hit[0] is not native:
                        if len(free_cache) >= 16:
                            free_cache.clear()
                        f_hit = (native, nt.structure_free_payload(payload, native, video_index))
                        free_cache[f_key] = f_hit
                        print(
                            f"[TARA-H3 LocalMass] auto structure guidance w={cur_eff_sg:g} at sigma >= {sg_sigma_min:g}",
                            flush=True,
                        )
                    free_args = dict(args, c=dict(conds, minimax_payload=f_hit[1]))
                    free = fn(free_args["input"], free_args["timestep"], **free_args["c"])
                    result = nt.structure_guided(result, free, cur_eff_sg)

            # Closed-loop latent feedback: inspect x0_pred vs <Video 1> inside vs outside mask
            if adaptive_feedback and auto_scale and w3.ndim == 3 and fb_state["ref_norm"] is not None:
                with torch.no_grad():
                    pred_norm = _extract_video_tokens(result)
                    ref_norm = fb_state["ref_norm"]
                    if pred_norm is not None and tuple(pred_norm.shape[1:]) == tuple(w3.shape):
                        if tuple(ref_norm.shape[1:]) != tuple(pred_norm.shape[1:]):
                            print(
                                f"[TARA-H3 ClosedLoop] <Video 1> tokens {tuple(ref_norm.shape[1:])} resampled to the "
                                f"output grid {tuple(pred_norm.shape[1:])} (guide and output resolutions differ)",
                                flush=True,
                            )
                            ref_norm = fb_state["ref_norm"] = _match_video_tokens(ref_norm, pred_norm.shape[1:])
                        ref_norm = ref_norm.to(pred_norm.device)
                        cos_map = (pred_norm * ref_norm).sum(dim=0)  # [T, h, w]
                        m_dev = (w3 >= 0.5).to(pred_norm.device)
                        in_cnt = m_dev.sum(dim=(1, 2)).clamp(min=1)
                        out_cnt = (~m_dev).sum(dim=(1, 2)).clamp(min=1)
                        cos_in_t = (cos_map * m_dev.float()).sum(dim=(1, 2)) / in_cnt
                        cos_out_t = (cos_map * (~m_dev).float()).sum(dim=(1, 2)) / out_cnt
                        active_t = m_dev.any(dim=(1, 2))
                        # Ratio > 0.72 means the swapped region is still clinging closely to <Video 1>
                        ratio_t = cos_in_t / cos_out_t.clamp(min=0.15)
                        stuck_t = active_t & (ratio_t > 0.72) & (cos_in_t > 0.25)
                        n_stuck = int(stuck_t.sum().item())
                        n_act = int(active_t.sum().item())
                        mean_in = float(cos_in_t[active_t].mean().item()) if n_act else 0.0
                        mean_out = float(cos_out_t[active_t].mean().item()) if n_act else 0.0
                        mean_rat = float(ratio_t[active_t].mean().item()) if n_act else 0.0
                        print(
                            f"[TARA-H3 ClosedLoop] step {n} (sigma={sigma:.2f}): "
                            f"cos_in={mean_in:.3f}, cos_out={mean_out:.3f}, ratio={mean_rat:.2f}, "
                            f"stuck={n_stuck}/{n_act}",
                            flush=True,
                        )
                        if not is_person and n_stuck > 0:
                            base_next = math.log(max(1e-4, eff_mass)) if (n + 1) <= eff_hi else 0.0
                            # Escalate beyond 0.02 -> 0.002 + per-frame <Picture 1> boost ONLY on
                            # frames that are genuinely stuck (never touching already-swapped frames or t=0).
                            stuck_dl = math.log(0.002) if eff_mass <= 0.025 else math.log(0.02)
                            per_frame_dl = torch.where(
                                stuck_t,
                                torch.tensor(stuck_dl, device=pred_norm.device),
                                torch.tensor(base_next, device=pred_norm.device),
                            )
                            fb_state["dl_override"] = per_frame_dl.view(-1, 1, 1).expand_as(m_dev).reshape(-1).cpu()
                            per_frame_pb = torch.where(
                                stuck_t,
                                torch.tensor(1.5, device=pred_norm.device),
                                torch.tensor(0.0, device=pred_norm.device),
                            )
                            if per_frame_pb.numel() > 0:
                                per_frame_pb[0] = 0.0
                            fb_state["pb_override"] = per_frame_pb.view(-1, 1, 1).expand_as(m_dev).reshape(-1).cpu()
                            fb_state["override_on"] = True
                        else:
                            fb_state["override_on"] = False
                            fb_state["dl_override"] = None
                            fb_state["pb_override"] = None

            return result

        m.set_model_unet_function_wrapper(wrapper)
        return (m,)


NODE_CLASS_MAPPINGS = {
    "LFH3SwapRoles": LFH3SwapRoles,
    "LFH3VJepa2WhereMap": LFH3VJepa2WhereMap,
    "LFH3MaskToWhereMap": LFH3MaskToWhereMap,
    "LFH3AutoTimedPrompt": LFH3AutoTimedPrompt,
    "LFH3LocalMassControl": LFH3LocalMassControl,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LFH3SwapRoles": "TARA H3 Swap Roles (Qwen3-VL Plato's Key)",
    "LFH3VJepa2WhereMap": "TARA H3 OWLv2 + V-JEPA 2 Where Map",
    "LFH3MaskToWhereMap": "TARA H3 Mask (SuperSAM / Molmo / SAM3) -> Where Map",
    "LFH3AutoTimedPrompt": "TARA H3 Auto Timed Swap Prompt",
    "LFH3LocalMassControl": "TARA H3 Local Reference Mass Control",
}
