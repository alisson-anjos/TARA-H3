"""Native ComfyUI loaders for V-JEPA 2 and OWLv2 — zero `transformers` dependency.

Reuses ComfyUI's own mechanisms whenever running inside ComfyUI:
  - `folder_paths.models_dir` (`ComfyUI/models/vjepa2/` and `ComfyUI/models/detection/owlv2/`)
  - `comfy.utils.load_torch_file`
  - `comfy.ops.disable_weight_init`
  - `comfy.ldm.modules.attention.optimized_attention`
  - `comfy.model_management` (`get_torch_device`, `should_use_bf16`, `soft_empty_cache`)

Falls back gracefully to standard PyTorch / safetensors in standalone unit tests.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore
try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore
import torch
import torch.nn as nn
import torch.nn.functional as F

VJEPA2_MEAN = (0.485, 0.456, 0.406)
VJEPA2_STD = (0.229, 0.224, 0.225)
OWLV2_MEAN = (0.48145466, 0.4578275, 0.40821073)
OWLV2_STD = (0.26862954, 0.26130258, 0.27577711)


# ---------------------------------------------------------------------------
# ComfyUI native hooks with clean standalone fallbacks
# ---------------------------------------------------------------------------


def _comfy_ops():
    try:
        import comfy.ops  # type: ignore

        return comfy.ops.disable_weight_init
    except Exception:
        return nn


def _load_safetensors_state(path: Path) -> dict[str, torch.Tensor]:
    try:
        import comfy.utils  # type: ignore

        return comfy.utils.load_torch_file(str(path), safe_load=True)
    except Exception:
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")


def get_compute_device_and_dtype(device: str | torch.device | None = None) -> tuple[torch.device, torch.dtype]:
    try:
        import comfy.model_management as mm  # type: ignore

        dev = mm.get_torch_device() if device is None else torch.device(device)
        if dev.type == "cuda":
            dtype = torch.bfloat16 if mm.should_use_bf16(dev) else torch.float16
        else:
            dtype = torch.float32
        return dev, dtype
    except Exception:
        if device is None:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        return dev, dtype


def release_vram() -> None:
    try:
        import comfy.model_management as mm  # type: ignore

        mm.soft_empty_cache()
    except Exception:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _optimized_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """q, k, v: (B, heads, N, head_dim) -> (B, N, heads * head_dim)."""
    try:
        from comfy.ldm.modules.attention import optimized_attention  # type: ignore

        return optimized_attention(q, k, v, heads, mask=mask, skip_reshape=True)
    except Exception:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)


def _models_subdir(subpath: str) -> Path:
    try:
        import folder_paths  # type: ignore

        base = Path(folder_paths.models_dir) / subpath
    except Exception:
        base = Path.home() / ".cache" / "tara_h3" / "models" / subpath
    base.mkdir(parents=True, exist_ok=True)
    return base


def _ensure_hf_files(repo_id: str, local_dir: Path, filenames: tuple[str, ...]) -> dict[str, Path]:
    """Ensure required model files exist in `local_dir`, downloading via huggingface_hub if missing."""
    local_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname in filenames:
        dst = local_dir / fname
        if not dst.is_file():
            from huggingface_hub import hf_hub_download

            print(f"[TARA-H3] Downloading {repo_id}/{fname} -> {dst}", flush=True)
            cached = Path(hf_hub_download(repo_id=repo_id, filename=fname))
            # Prefer symlink when on same filesystem to avoid duplicating GBs of HF cache, else copy
            try:
                dst.symlink_to(cached.resolve())
            except Exception:
                dst.write_bytes(cached.read_bytes())
        paths[fname] = dst
    return paths


# ---------------------------------------------------------------------------
# Native ComfyUI V-JEPA 2 Encoder (3D RoPE ViT, partial-layer loading)
# ---------------------------------------------------------------------------


def _vjepa2_rotate(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Exact V-JEPA 2 1D rotary embedding matching `modeling_vjepa2.rotate_queries_or_keys`."""
    D = x.shape[-1]
    omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
    omega = omega / (D / 2.0)
    omega = 1.0 / (10000.0**omega)
    freq = pos.unsqueeze(-1).to(x.dtype) * omega
    emb_sin = freq.sin().repeat(1, 1, 1, 2)
    emb_cos = freq.cos().repeat(1, 1, 1, 2)
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return (x * emb_cos) + (y * emb_sin)


class _VJEPA2RopeAttn(nn.Module):
    def __init__(self, hidden: int, heads: int, qkv_bias: bool, ops):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.d_dim = int(2 * ((self.head_dim // 3) // 2))
        self.h_dim = self.d_dim
        self.w_dim = self.d_dim
        self.query = ops.Linear(hidden, hidden, bias=qkv_bias)
        self.key = ops.Linear(hidden, hidden, bias=qkv_bias)
        self.value = ops.Linear(hidden, hidden, bias=qkv_bias)
        self.proj = ops.Linear(hidden, hidden, bias=True)

    def _apply_rope(self, qk: torch.Tensor, pos_ids: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        d_pos, h_pos, w_pos = pos_ids
        s = 0
        qkd = _vjepa2_rotate(qk[..., s : s + self.d_dim], d_pos)
        s += self.d_dim
        qkh = _vjepa2_rotate(qk[..., s : s + self.h_dim], h_pos)
        s += self.h_dim
        qkw = _vjepa2_rotate(qk[..., s : s + self.w_dim], w_pos)
        s += self.w_dim
        if s < self.head_dim:
            return torch.cat([qkd, qkh, qkw, qk[..., s:]], dim=-1)
        return torch.cat([qkd, qkh, qkw], dim=-1)

    def forward(self, x: torch.Tensor, pos_ids: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        B, N, C = x.shape
        q = self.query(x).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        q = self._apply_rope(q, pos_ids)
        k = self._apply_rope(k, pos_ids)
        out = _optimized_attn(q, k, v, self.heads)
        return self.proj(out)


class _VJEPA2Block(nn.Module):
    def __init__(self, hidden: int, heads: int, mlp_ratio: float, eps: float, qkv_bias: bool, ops):
        super().__init__()
        self.norm1 = ops.LayerNorm(hidden, eps=eps)
        self.attention = _VJEPA2RopeAttn(hidden, heads, qkv_bias, ops)
        self.norm2 = ops.LayerNorm(hidden, eps=eps)
        self.mlp = nn.Module()
        self.mlp.fc1 = ops.Linear(hidden, int(hidden * mlp_ratio), bias=True)
        self.mlp.fc2 = ops.Linear(int(hidden * mlp_ratio), hidden, bias=True)

    def forward(self, x: torch.Tensor, pos_ids: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), pos_ids)
        h = self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))
        return x + h


class NativeVJEPA2Encoder(nn.Module):
    """Native ComfyUI V-JEPA 2 encoder supporting partial-depth loading up to `max_layer`."""

    def __init__(self, cfg: dict, max_layer: int | None = None):
        super().__init__()
        ops = _comfy_ops()
        self.hidden_size = int(cfg["hidden_size"])
        self.patch_size = int(cfg["patch_size"])
        self.tubelet_size = int(cfg["tubelet_size"])
        self.crop_size = int(cfg.get("crop_size", 256))
        self.grid_size = self.crop_size // self.patch_size
        num_layers = int(cfg["num_hidden_layers"])
        self.num_layers = num_layers if max_layer is None else min(num_layers, int(max_layer))

        self.embeddings = nn.Module()
        self.embeddings.patch_embeddings = nn.Module()
        self.embeddings.patch_embeddings.proj = ops.Conv3d(
            int(cfg.get("in_chans", 3)),
            self.hidden_size,
            kernel_size=(self.tubelet_size, self.patch_size, self.patch_size),
            stride=(self.tubelet_size, self.patch_size, self.patch_size),
            bias=True,
        )
        self.layer = nn.ModuleList(
            [
                _VJEPA2Block(
                    self.hidden_size,
                    int(cfg["num_attention_heads"]),
                    float(cfg.get("mlp_ratio", 4.0)),
                    float(cfg.get("layer_norm_eps", 1e-6)),
                    bool(cfg.get("qkv_bias", True)),
                    ops,
                )
                for _ in range(self.num_layers)
            ]
        )

    def _pos_ids(self, n_tokens: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = torch.arange(n_tokens, device=device)
        tpf = self.grid_size * self.grid_size
        frame_ids = ids // tpf
        rem = ids - frame_ids * tpf
        height_ids = rem // self.grid_size
        width_ids = rem - height_ids * self.grid_size
        return frame_ids, height_ids, width_ids

    def forward_hidden_states(self, pixel_values_videos: torch.Tensor, target_layers: tuple[int, ...]) -> list[torch.Tensor]:
        """pixel_values_videos: (B, T, 3, H, W) -> list of (B, N, D) at each 1-based layer index in `target_layers`."""
        x = pixel_values_videos.permute(0, 2, 1, 3, 4)  # (B, 3, T, H, W)
        x = self.embeddings.patch_embeddings.proj(x).flatten(2).transpose(1, 2)  # (B, N, D)
        pos_ids = self._pos_ids(x.shape[1], x.device)
        wanted = set(target_layers)
        outputs: dict[int, torch.Tensor] = {}
        if 0 in wanted:
            outputs[0] = x
        for i, blk in enumerate(self.layer, start=1):
            x = blk(x, pos_ids)
            if i in wanted:
                outputs[i] = x
        return [outputs[li] for li in target_layers]


def load_native_vjepa2(
    model_id: str,
    max_layer: int,
    device: torch.device,
    dtype: torch.dtype,
) -> NativeVJEPA2Encoder:
    slug = model_id.split("/")[-1]
    local_dir = _models_subdir(f"vjepa2/{slug}")
    files = _ensure_hf_files(model_id, local_dir, ("config.json", "model.safetensors"))
    cfg = json.loads(files["config.json"].read_text(encoding="utf-8"))
    model = NativeVJEPA2Encoder(cfg, max_layer=max_layer)
    sd_raw = _load_safetensors_state(files["model.safetensors"])
    prefix = "encoder."
    sd = {k[len(prefix) :]: v for k, v in sd_raw.items() if k.startswith(prefix)}
    del sd_raw
    missing, _ = model.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"Native V-JEPA 2 missing keys: {missing[:6]}")
    return model.to(device=device, dtype=dtype).eval()


class NativeVJEPA2Predictor(nn.Module):
    """Native ComfyUI V-JEPA 2 12-layer Predictor (predicts masked tubelet features from visible context)."""

    def __init__(self, cfg: dict):
        super().__init__()
        ops = _comfy_ops()
        enc_hidden = int(cfg.get("hidden_size", 1024))
        pred_hidden = int(cfg.get("pred_hidden_size", 384))
        pred_heads = int(cfg.get("pred_num_attention_heads", 12))
        pred_layers = int(cfg.get("pred_num_hidden_layers", 12))
        pred_mlp = float(cfg.get("pred_mlp_ratio", 4.0))
        num_masks = int(cfg.get("pred_num_mask_tokens", 10))
        eps = float(cfg.get("layer_norm_eps", 1e-6))

        self.embed = ops.Linear(enc_hidden, pred_hidden, bias=True)
        self.mask_tokens = nn.Parameter(torch.zeros(num_masks, 1, 1, pred_hidden))
        self.layers = nn.ModuleList(
            [_VJEPA2Block(pred_hidden, pred_heads, pred_mlp, eps, True, ops) for _ in range(pred_layers)]
        )
        self.norm = ops.LayerNorm(pred_hidden, eps=eps)
        self.proj = ops.Linear(pred_hidden, enc_hidden, bias=True)

    def forward(
        self,
        ctx_feat: torch.Tensor,
        ctx_pos: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        tgt_pos: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Predict target token features [B, N_tgt, enc_hidden] from visible context [B, N_ctx, enc_hidden]."""
        B, N_ctx, _ = ctx_feat.shape
        N_tgt = int(tgt_pos[0].shape[0])
        x_ctx = self.embed(ctx_feat)
        x_tgt = self.mask_tokens[0].expand(B, N_tgt, -1)
        x = torch.cat([x_ctx, x_tgt], dim=1)
        pos_ids = (
            torch.cat([ctx_pos[0], tgt_pos[0]], dim=0),
            torch.cat([ctx_pos[1], tgt_pos[1]], dim=0),
            torch.cat([ctx_pos[2], tgt_pos[2]], dim=0),
        )
        for blk in self.layers:
            x = blk(x, pos_ids)
        return self.proj(self.norm(x[:, N_ctx:]))


def load_native_vjepa2_with_predictor(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[NativeVJEPA2Encoder, nn.Module, NativeVJEPA2Predictor]:
    """Load full 24-layer V-JEPA 2 encoder + layernorm + 12-layer predictor from the same local safetensors."""
    slug = model_id.split("/")[-1]
    local_dir = _models_subdir(f"vjepa2/{slug}")
    files = _ensure_hf_files(model_id, local_dir, ("config.json", "model.safetensors"))
    cfg = json.loads(files["config.json"].read_text(encoding="utf-8"))
    ops = _comfy_ops()
    num_layers = int(cfg.get("num_hidden_layers", 24))
    enc = NativeVJEPA2Encoder(cfg, max_layer=num_layers)
    enc_ln = ops.LayerNorm(int(cfg.get("hidden_size", 1024)), eps=float(cfg.get("layer_norm_eps", 1e-6)))
    pred = NativeVJEPA2Predictor(cfg)

    sd_raw = _load_safetensors_state(files["model.safetensors"])
    sd_enc, sd_ln, sd_pred = {}, {}, {}
    for k, v in sd_raw.items():
        if k.startswith("encoder.layernorm."):
            sd_ln[k[len("encoder.layernorm.") :]] = v
        elif k.startswith("encoder."):
            sd_enc[k[len("encoder.") :]] = v
        elif k.startswith("predictor."):
            sub = k[len("predictor.") :]
            if sub.startswith("embeddings.predictor_embeddings."):
                sd_pred["embed." + sub.split("predictor_embeddings.")[1]] = v
            elif sub == "embeddings.mask_tokens":
                sd_pred["mask_tokens"] = v
            elif sub.startswith("layer."):
                sd_pred["layers." + sub[len("layer.") :]] = v
            elif sub.startswith("layernorm."):
                sd_pred["norm." + sub[len("layernorm.") :]] = v
            elif sub.startswith("proj."):
                sd_pred[sub] = v
    del sd_raw

    m_enc, _ = enc.load_state_dict(sd_enc, strict=False)
    m_ln, _ = enc_ln.load_state_dict(sd_ln, strict=True)
    m_pred, _ = pred.load_state_dict(sd_pred, strict=True)
    if m_enc or m_ln or m_pred:
        raise RuntimeError(f"Native V-JEPA 2 predictor missing keys: enc={m_enc[:4]} ln={m_ln[:4]} pred={m_pred[:4]}")
    return (
        enc.to(device=device, dtype=dtype).eval(),
        enc_ln.to(device=device, dtype=dtype).eval(),
        pred.to(device=device, dtype=dtype).eval(),
    )


# ---------------------------------------------------------------------------
# Pure-Python OpenAI CLIP BPE Tokenizer (for OWLv2 — zero `transformers`)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


class NativeCLIPTokenizer:
    """Exact OpenAI CLIP byte-level BPE tokenizer reading `vocab.json` + `merges.txt`."""

    def __init__(self, vocab_path: Path, merges_path: Path, max_length: int = 16):
        self.encoder: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
        merges_lines = merges_path.read_text(encoding="utf-8").splitlines()[1 : 49152 - 256 - 2 + 1]
        self.bpe_ranks = {tuple(line.split()): i for i, line in enumerate(merges_lines)}
        self.byte_encoder = _bytes_to_unicode()
        self.cache: dict[str, str] = {"<|startoftext|>": "<|startoftext|>", "<|endoftext|>": "<|endoftext|>"}
        self.pat = re.compile(
            r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]|[^\s\da-zA-Z]+",
            re.IGNORECASE,
        )
        self.bos_id = self.encoder["<|startoftext|>"]
        self.eos_id = self.encoder["<|endoftext|>"]
        self.max_length = max_length

    def _bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = _get_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        res = " ".join(word)
        self.cache[token] = res
        return res

    def encode_batch(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        ids_list = []
        mask_list = []
        for text in texts:
            clean = re.sub(r"\s+", " ", text).strip().lower()
            bpe_tokens = [self.bos_id]
            for tok in re.findall(self.pat, clean):
                enc = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
                for sub in self._bpe(enc).split(" "):
                    if sub in self.encoder:
                        bpe_tokens.append(self.encoder[sub])
            bpe_tokens = bpe_tokens[: self.max_length - 1] + [self.eos_id]
            attn = [1] * len(bpe_tokens) + [0] * (self.max_length - len(bpe_tokens))
            bpe_tokens = bpe_tokens + [0] * (self.max_length - len(bpe_tokens))
            ids_list.append(bpe_tokens)
            mask_list.append(attn)
        return torch.tensor(ids_list, dtype=torch.long), torch.tensor(mask_list, dtype=torch.long)


# ---------------------------------------------------------------------------
# Native ComfyUI OWLv2 Detector (CLIP Text + Vision + Class/Box Heads)
# ---------------------------------------------------------------------------


def _quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


class _CLIPEncoderLayer(nn.Module):
    def __init__(self, hidden: int, intermediate: int, heads: int, eps: float, ops):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.layer_norm1 = ops.LayerNorm(hidden, eps=eps)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = ops.Linear(hidden, hidden)
        self.self_attn.k_proj = ops.Linear(hidden, hidden)
        self.self_attn.v_proj = ops.Linear(hidden, hidden)
        self.self_attn.out_proj = ops.Linear(hidden, hidden)
        self.layer_norm2 = ops.LayerNorm(hidden, eps=eps)
        self.mlp = nn.Module()
        self.mlp.fc1 = ops.Linear(hidden, intermediate)
        self.mlp.fc2 = ops.Linear(intermediate, hidden)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N, C = x.shape
        h = self.layer_norm1(x)
        q = self.self_attn.q_proj(h).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        k = self.self_attn.k_proj(h).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        v = self.self_attn.v_proj(h).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        x = x + self.self_attn.out_proj(_optimized_attn(q, k, v, self.heads, mask=attn_mask))
        x = x + self.mlp.fc2(_quick_gelu(self.mlp.fc1(self.layer_norm2(x))))
        return x


class NativeOWLv2Detector(nn.Module):
    """Native ComfyUI OWLv2 zero-shot object detector (base-patch16 & large-patch14)."""

    def __init__(self, cfg: dict):
        super().__init__()
        ops = _comfy_ops()
        tcfg = cfg.get("text_config", {})
        vcfg = cfg.get("vision_config", {})
        t_hidden = int(tcfg.get("hidden_size", 512))
        t_inter = int(tcfg.get("intermediate_size", 2048))
        t_heads = int(tcfg.get("num_attention_heads", 8))
        t_layers = int(tcfg.get("num_hidden_layers", 12))
        t_vocab = int(tcfg.get("vocab_size", 49408))
        t_maxpos = int(tcfg.get("max_position_embeddings", 16))
        t_eps = float(tcfg.get("layer_norm_eps", 1e-5))

        v_hidden = int(vcfg.get("hidden_size", 768))
        v_inter = int(vcfg.get("intermediate_size", 3072))
        v_heads = int(vcfg.get("num_attention_heads", 12))
        v_layers = int(vcfg.get("num_hidden_layers", 12))
        self.image_size = int(vcfg.get("image_size", 960))
        self.patch_size = int(vcfg.get("patch_size", 16))
        self.grid = self.image_size // self.patch_size
        v_eps = float(vcfg.get("layer_norm_eps", 1e-5))
        proj_dim = int(cfg.get("projection_dim", 512))

        self.owlv2 = nn.Module()
        # Text model
        self.owlv2.text_model = nn.Module()
        self.owlv2.text_model.embeddings = nn.Module()
        self.owlv2.text_model.embeddings.token_embedding = ops.Embedding(t_vocab, t_hidden)
        self.owlv2.text_model.embeddings.position_embedding = ops.Embedding(t_maxpos, t_hidden)
        self.owlv2.text_model.encoder = nn.Module()
        self.owlv2.text_model.encoder.layers = nn.ModuleList(
            [_CLIPEncoderLayer(t_hidden, t_inter, t_heads, t_eps, ops) for _ in range(t_layers)]
        )
        self.owlv2.text_model.final_layer_norm = ops.LayerNorm(t_hidden, eps=t_eps)
        self.owlv2.text_projection = ops.Linear(t_hidden, proj_dim, bias=False)

        # Vision model
        self.owlv2.vision_model = nn.Module()
        self.owlv2.vision_model.embeddings = nn.Module()
        self.owlv2.vision_model.embeddings.class_embedding = nn.Parameter(torch.empty(v_hidden))
        self.owlv2.vision_model.embeddings.patch_embedding = ops.Conv2d(
            3, v_hidden, kernel_size=self.patch_size, stride=self.patch_size, bias=False
        )
        self.owlv2.vision_model.embeddings.position_embedding = ops.Embedding(self.grid * self.grid + 1, v_hidden)
        self.owlv2.vision_model.pre_layernorm = ops.LayerNorm(v_hidden, eps=v_eps)
        self.owlv2.vision_model.encoder = nn.Module()
        self.owlv2.vision_model.encoder.layers = nn.ModuleList(
            [_CLIPEncoderLayer(v_hidden, v_inter, v_heads, v_eps, ops) for _ in range(v_layers)]
        )
        self.owlv2.vision_model.post_layernorm = ops.LayerNorm(v_hidden, eps=v_eps)

        # Detection heads
        self.layer_norm = ops.LayerNorm(v_hidden, eps=v_eps)
        self.class_head = nn.Module()
        self.class_head.dense0 = ops.Linear(v_hidden, proj_dim)
        self.class_head.logit_scale = ops.Linear(v_hidden, 1)
        self.class_head.logit_shift = ops.Linear(v_hidden, 1)

        self.box_head = nn.Module()
        self.box_head.dense0 = ops.Linear(v_hidden, v_hidden)
        self.box_head.dense1 = ops.Linear(v_hidden, v_hidden)
        self.box_head.dense2 = ops.Linear(v_hidden, 4)

        self.register_buffer("box_bias", self._compute_box_bias(self.grid, self.grid), persistent=False)

    @staticmethod
    def _compute_box_bias(h: int, w: int) -> torch.Tensor:
        xs = torch.arange(1, w + 1, dtype=torch.float32)
        ys = torch.arange(1, h + 1, dtype=torch.float32)
        xx, yy = torch.meshgrid(xs, ys, indexing="xy")
        coords = torch.stack((xx / w, yy / h), dim=-1).view(-1, 2).clamp(0.0, 1.0)
        coord_bias = torch.log(coords + 1e-4) - torch.log1p(-coords + 1e-4)
        size = torch.full_like(coord_bias, 1.0)
        size[..., 0] /= w
        size[..., 1] /= h
        size_bias = torch.log(size + 1e-4) - torch.log1p(-size + 1e-4)
        return torch.cat([coord_bias, size_bias], dim=-1)  # (h*w, 4)

    def encode_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        x = self.owlv2.text_model.embeddings.token_embedding(input_ids) + self.owlv2.text_model.embeddings.position_embedding(pos)
        causal = torch.full((1, 1, L, L), float("-inf"), device=x.device, dtype=x.dtype).triu(1)
        for layer in self.owlv2.text_model.encoder.layers:
            x = layer(x, attn_mask=causal)
        x = self.owlv2.text_model.final_layer_norm(x)
        # Pool at EOS token (highest token id in CLIP vocabulary: 49407)
        eos_idx = input_ids.argmax(dim=-1)
        pooled = x[torch.arange(B, device=x.device), eos_idx]
        return self.owlv2.text_projection(pooled)

    def forward_images(self, pixel_values: torch.Tensor, text_embeds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """pixel_values: (B, 3, S, S), text_embeds: (Q, D) -> (logits[B, P, Q], boxes_cxcywh[B, P, 4]) in float32."""
        B = pixel_values.shape[0]
        patches = self.owlv2.vision_model.embeddings.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        cls = self.owlv2.vision_model.embeddings.class_embedding.view(1, 1, -1).expand(B, 1, -1).to(patches.dtype)
        x = torch.cat([cls, patches], dim=1)
        pos_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        x = x + self.owlv2.vision_model.embeddings.position_embedding(pos_ids)
        x = self.owlv2.vision_model.pre_layernorm(x)
        for layer in self.owlv2.vision_model.encoder.layers:
            x = layer(x)
        x = self.owlv2.vision_model.post_layernorm(x)
        img_feats = self.layer_norm(x[:, 1:, :] * x[:, :1, :])  # (B, P, D)

        # Class head
        img_cls = self.class_head.dense0(img_feats)
        img_cls = img_cls / (torch.linalg.norm(img_cls, dim=-1, keepdim=True) + 1e-6)
        q_emb = text_embeds / (torch.linalg.norm(text_embeds, dim=-1, keepdim=True) + 1e-6)
        logits = torch.einsum("bpd,qd->bpq", img_cls, q_emb)
        shift = self.class_head.logit_shift(img_feats)
        scale = F.elu(self.class_head.logit_scale(img_feats)) + 1.0
        logits = ((logits + shift) * scale).float()

        # Box head
        bx = F.gelu(self.box_head.dense0(img_feats))
        bx = F.gelu(self.box_head.dense1(bx))
        boxes = torch.sigmoid(self.box_head.dense2(bx).float() + self.box_bias.to(img_feats.device))
        return logits, boxes


def preprocess_owlv2_images(pil_batch: list[Image.Image], image_size: int) -> torch.Tensor:
    """Exact OWLv2 image preprocessing: pad bottom-right with gray (0.5) to square, bilinear resize, CLIP norm."""
    tensors = []
    for im in pil_batch:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0  # (H, W, 3)
        H, W = arr.shape[:2]
        side = max(H, W)
        if H != W:
            canvas = np.full((side, side, 3), 0.5, dtype=np.float32)
            canvas[:H, :W] = arr
            arr = canvas
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, side, side)
        t = F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False, antialias=False)
        tensors.append(t)
    batch = torch.cat(tensors, dim=0)
    mean = torch.tensor(OWLV2_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(OWLV2_STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (batch - mean) / std


def load_native_owlv2(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[NativeOWLv2Detector, NativeCLIPTokenizer]:
    slug = model_id.split("/")[-1]
    local_dir = _models_subdir(f"detection/owlv2/{slug}")
    files = _ensure_hf_files(model_id, local_dir, ("config.json", "model.safetensors", "vocab.json", "merges.txt"))
    cfg = json.loads(files["config.json"].read_text(encoding="utf-8"))
    model = NativeOWLv2Detector(cfg)
    sd = _load_safetensors_state(files["model.safetensors"])
    missing, _ = model.load_state_dict(sd, strict=False)
    del sd
    if missing:
        raise RuntimeError(f"Native OWLv2 missing keys: {missing[:6]}")
    tokenizer = NativeCLIPTokenizer(files["vocab.json"], files["merges.txt"], max_length=16)
    return model.to(device=device, dtype=dtype).eval(), tokenizer
