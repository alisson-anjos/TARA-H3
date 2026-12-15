"""Unit tests for TARA-H3 Universal Video Swap modules."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tara_h3 import h3_vjepa2_where as vw
from tara_h3.minimax_h3_universal_swap import LFH3AutoTimedPrompt, LFH3MaskToWhereMap


def test_latent_to_pixel_roundtrip_matches_h3_vae_stride():
    num_frames = 141
    total_latents = vw.latent_of(num_frames - 1) + 1
    assert total_latents == 42
    for t in range(total_latents):
        px = vw.latent_to_pixel_frame(t, num_frames)
        assert vw.latent_of(px) == t


def test_shot_aware_bridges_mid_shot_turn_but_keeps_cutaway_zero():
    torch.manual_seed(2)
    bg = F.normalize(torch.randn(1, 1, 1, 32), dim=-1)
    obj = F.normalize(torch.randn(1, 1, 1, 32), dim=-1)
    obj = F.normalize(obj - (obj * bg).sum(-1, keepdim=True) * bg, dim=-1)
    feats = bg.expand(20, 16, 16, 32).clone()
    feats[0:6, 2:6, 2:6] = obj
    feats[14:20, 2:6, 2:6] = obj
    feats = F.normalize(feats, dim=-1)

    T_h3, h, w = 10, 8, 8
    owl_map = torch.zeros((T_h3, h, w))
    owl_scores = torch.zeros(T_h3)
    owl_map[0:2, 1:3, 1:3] = 0.55
    owl_scores[0:2] = 0.55
    owl_map[8:10, 1:3, 1:3] = 0.55
    owl_scores[8:10] = 0.55

    where_single, _, _ = vw.fuse_owlv2_vjepa2_where_map(
        owl_map, owl_scores, feats, (T_h3, h, w), num_frames=40,
        owl_threshold=0.25, sim_threshold=0.56, margin=0, shot_ids=[0] * T_h3,
    )
    assert where_single.reshape(T_h3, -1).any(dim=1).all()

    shot_ids_cut = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
    where_cut, _, _ = vw.fuse_owlv2_vjepa2_where_map(
        owl_map, owl_scores, feats, (T_h3, h, w), num_frames=40,
        owl_threshold=0.25, sim_threshold=0.56, margin=0, shot_ids=shot_ids_cut,
    )
    assert where_cut[3:7].sum() == 0
    assert where_cut[0:2].sum() > 0 and where_cut[8:10].sum() > 0


def test_mask_to_where_map_and_auto_timed_prompt():
    imgs = torch.zeros((141, 384, 672, 3))
    mask = torch.zeros((141, 384, 672))
    mask[0:60, :, :] = 1.0  # macro intro
    mask[80:141, 100:260, 200:460] = 1.0  # open shot
    where, preview, info = LFH3MaskToWhereMap().convert(mask, imgs, threshold=0.20, margin=0)
    assert where.shape == (42, 12, 21)
    assert preview.shape == (42, 384, 672, 3)
    assert "Mask->TARA_WHERE" in info

    (prompt,) = LFH3AutoTimedPrompt().build(where, "package", "book", num_frames=141, fps=24.0)
    assert "Extreme macro close-up of <Subject 1>" in prompt
    assert "Keep the original shot unchanged" in prompt
    assert "Never copy the background or setting of <Picture 1>" in prompt


def test_universal_swap_nodes_have_descriptions_and_tooltips():
    from tara_h3.minimax_h3_universal_swap import NODE_CLASS_MAPPINGS
    from tara_h3.h3_jepa_guider import NODE_CLASS_MAPPINGS as JEPA_MAPPINGS

    all_nodes = {**NODE_CLASS_MAPPINGS, **JEPA_MAPPINGS}
    assert len(all_nodes) == 6
    for name, cls in all_nodes.items():
        assert getattr(cls, "DESCRIPTION", "").strip(), f"{name} missing DESCRIPTION"
        spec = cls.INPUT_TYPES()
        for group in ("required", "optional"):
            for param, cfg in spec.get(group, {}).items():
                assert len(cfg) >= 2 and isinstance(cfg[1], dict), f"{name}.{param} missing metadata dict"
                assert cfg[1].get("tooltip", "").strip(), f"{name}.{param} missing tooltip"


def test_shot_starts_never_isolates_opening_iframe():
    import pytest

    pytest.importorskip("numpy")
    from tara_h3.minimax_h3_where_swap import _shot_starts

    # Frame 0 differs starkly from frames 1..38 (e.g., fade-in or rapid entry),
    # plus a genuine camera cut at pixel frame 20 (latent 6).
    imgs = torch.zeros((39, 64, 64, 3), dtype=torch.float32)
    imgs[0] = 1.0
    imgs[1:20] = 0.1
    imgs[20:] = 0.9
    starts = _shot_starts(imgs, T=12)
    assert starts[0] == 0
    assert 1 not in starts, f"Degenerate 0-0 opening shot detected: {starts}"
    assert len(starts) == 2 and starts[1] >= 2
