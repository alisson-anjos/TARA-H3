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


def test_local_spatial_v_blur_preserves_background_and_k():
    from types import SimpleNamespace
    from tara_h3 import minimax_h3_temporal_fast as fast
    from tara_h3.minimax_h3_universal_swap import _MASS_ST, _install_local_mass

    _install_local_mass()
    T_f, h_f, w_f = 2, 4, 4
    N_src = T_f * h_f * w_f
    # Sequence: [text(4), source(32), target(32)]
    sa, sb, ta, tb = 4, 4 + N_src, 4 + N_src, 4 + 2 * N_src
    L = tb
    torch.manual_seed(0)
    q = torch.randn(1, 2, L, 8)
    k = torch.randn(1, 2, L, 8)
    v = torch.randn(1, 2, L, 8)
    # Give background huge magnitude so any bleed into foreground would be obvious
    w3 = torch.zeros((T_f, h_f, w_f))
    w3[:, 1:3, 1:3] = 1.0
    bg_mask = (w3.flatten() < 0.5)
    v[:, :, sa:sb][:, :, bg_mask] = 1000.0
    v[:, :, sa:sb][:, :, ~bg_mask] = 1.0

    captured = {}

    def fake_flash(qq, kk, vv):
        return torch.zeros_like(qq), torch.zeros(qq.shape[:3])

    plan = SimpleNamespace(
        source_start=sa,
        source_stop=sb,
        target_start=ta,
        target_stop=tb,
        frames=T_f,
        source_frame_rows=h_f * w_f,
        target_frame_rows=h_f * w_f,
        cap=0.0,
        corrections=[],
        mass_log=0.0,
        preserve_mass=False,
    )

    orig_prev = fast.attention
    # Call our installed wrapper at block 24 (inside 24..40) with v_blur_k=3, kv_val=0.5, kv_key=1.0
    _MASS_ST["ctrl"] = {
        "on": True,
        "w": w3.flatten(),
        "w3_shape": (T_f, h_f, w_f),
        "delta_log": 0.0,
        "kv_key": 1.0,
        "kv_val": 0.5,
        "v_blur_k": 3,
        "kv_b0": 24,
        "kv_b1": 40,
        "pic_boost": 0.0,
        "img_spans": [],
        "text_boost": 0.0,
        "text_span": None,
        "ref_key_masks": [],
        "first_block": 0,
        "last_block": 49,
        "block": 24,
        "calls": 0,
    }
    def spy_flash(qq, kk, vv):
        captured["k"] = kk.clone()
        captured["v"] = vv.clone()
        return fake_flash(qq, kk, vv)

    try:
        fast.attention(q, k, v, plan, flash=spy_flash)
    finally:
        _MASS_ST["ctrl"] = None

    assert torch.equal(captured["k"], k), "Post-RoPE K must stay 100% untouched during V-blur"
    v_src = captured["v"][:, :, sa:sb]
    assert torch.equal(v_src[:, :, bg_mask], v[:, :, sa:sb][:, :, bg_mask]), "Background V must stay untouched"
    assert torch.allclose(v_src[:, :, ~bg_mask], torch.ones_like(v_src[:, :, ~bg_mask]), atol=1e-4), (
        "Background magnitude must never bleed into normalized masked foreground V-blur"
    )
    assert orig_prev is not None


def test_fill_mask_holes_closes_interior_gaps_without_touching_border():
    m = torch.zeros((7, 7), dtype=torch.bool)
    m[1:6, 1:6] = True
    m[3, 3] = False  # enclosed interior hole (e.g. eye/face token)
    filled = vw._fill_mask_holes(m)
    assert bool(filled[3, 3].item()), "Enclosed interior hole must be filled"
    assert not bool(filled[0, 0].item()) and not bool(filled[6, 6].item()), "Border background must stay False"


def test_multicue_sbd_catches_real_cut_and_ignores_smooth_pan():
    from tara_h3.minimax_h3_where_swap import _shot_starts

    # 34 frames (T=10): frames 0..16 = textured vertical gradient with smooth pan,
    # frames 17..33 = completely different checkerboard scene (real cut at f=17 -> lat 5).
    H, W = 64, 64
    yy = torch.linspace(0.0, 1.0, H).view(H, 1).expand(H, W)
    xx = torch.linspace(0.0, 1.0, W).view(1, W).expand(H, W)
    frames = []
    for i in range(17):
        shift = (xx + i * 0.015) % 1.0
        img = torch.stack([shift, 0.2 * yy, 1.0 - shift], dim=-1)
        frames.append(img)
    cb = (((torch.arange(H).view(H, 1) // 8) + (torch.arange(W).view(1, W) // 8)) % 2).float()
    for _ in range(17):
        img = torch.stack([0.1 + 0.8 * cb, 0.8 - 0.6 * cb, 0.2 * torch.ones_like(cb)], dim=-1)
        frames.append(img)
    video = torch.stack(frames, dim=0)
    starts = _shot_starts(video, T=10)
    assert starts == [0, 5], f"Expected exact single cut at latent 5, got {starts}"


def test_auto_timed_prompt_headers_for_person_vs_object():
    from tara_h3.minimax_h3_universal_swap import LFH3AutoTimedPrompt

    where = torch.zeros((6, 4, 4), dtype=torch.float32)
    where[:, 1:3, 1:3] = 1.0  # 25% coverage (normal non-macro object)
    node = LFH3AutoTimedPrompt()
    (person_prompt,) = node.build(where, "woman", "redhead woman", num_frames=21, fps=24.0)
    (object_prompt,) = node.build(where, "phone", "pistol", num_frames=21, fps=24.0)
    assert person_prompt.startswith("character_swap:\n"), "Person swaps must keep character_swap: header"
    assert not object_prompt.startswith("object_swap:"), "Object swaps must start directly with subject_definitions:"
    assert object_prompt.startswith("subject_definitions:\n")
    assert "adapting shape and size naturally" in object_prompt


def test_local_mass_supports_per_token_pic_boost_tensor():
    from tara_h3.minimax_h3_universal_swap import _MASS_ST, _install_local_mass
    from tara_h3 import minimax_h3_temporal_fast as fast

    _install_local_mass()
    T, h, w_g = 2, 2, 2
    R = h * w_g
    sa, sb = 4, 4 + T * R
    ta, tb = sb, sb + T * R
    S = tb
    pos = torch.zeros((S, 3))
    for t in range(T):
        pos[sa + t * R : sa + (t + 1) * R, 0] = t * 40.0
        pos[ta + t * R : ta + (t + 1) * R, 0] = t * 40.0
    src = torch.zeros(S, dtype=torch.bool); src[sa:sb] = True
    tgt = torch.zeros(S, dtype=torch.bool); tgt[ta:tb] = True
    plan = fast.make_plan(pos, src, tgt, strength=2.0, window=0.2, falloff=0.25, cap=6.0)
    q = torch.randn(1, 2, S, 16)
    k = torch.randn(1, 2, S, 16)
    v = torch.randn(1, 2, S, 16)

    def fake_flash(qq, kk, vv):
        scores = torch.matmul(qq, kk.transpose(-2, -1)) / (qq.shape[-1] ** 0.5)
        lse = torch.logsumexp(scores, dim=-1)
        out = torch.matmul(torch.softmax(scores, dim=-1), vv)
        return out, lse

    w_tok = torch.ones(T * R)
    pb_tok = torch.cat([torch.zeros(R), torch.full((R,), 2.0)])
    _MASS_ST["ctrl"] = {
        "on": True,
        "w": w_tok,
        "w_soft": w_tok,
        "w3_shape": (T, h, w_g),
        "delta_log": -2.0,
        "kv_key": 1.0,
        "kv_val": 1.0,
        "v_blur_k": 0,
        "kv_b0": 24,
        "kv_b1": 40,
        "pic_boost": pb_tok,
        "img_spans": [(0, 4)],
        "text_boost": 0.0,
        "text_span": None,
        "ref_key_masks": [],
        "first_block": 0,
        "last_block": 49,
        "block": 0,
        "calls": 0,
    }
    try:
        out = fast.attention(q, k, v, plan, flash=fake_flash)
        assert out.shape == q.shape and torch.isfinite(out).all()
    finally:
        _MASS_ST["ctrl"] = None


def test_kijai_2d_taeh3_loader_and_decode_cpu():
    from tara_h3.h3_jepa_guider import _build_kijai_taeh3_2d, _load_taeh3_from_state_dict, _taeh3_decode_cuda

    ref = _build_kijai_taeh3_2d()
    sd = ref.decoder.state_dict()
    assert "1.weight" in sd and "23.weight" in sd and tuple(sd["1.weight"].shape) == (96, 24, 3, 3)
    loaded = _load_taeh3_from_state_dict(sd)
    assert loaded is not None and getattr(loaded, "is_2d_taeh3", False)
    x_lat = torch.randn(1, 24, 3, 4, 4)
    rgb = _taeh3_decode_cuda(loaded, x_lat)
    assert tuple(rgb.shape) == (1, 3, 3, 64, 64)
    assert float(rgb.min()) >= 0.0 and float(rgb.max()) <= 1.0
