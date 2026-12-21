"""The closed loop compares the generated video's tokens with <Video 1>'s; the guide may come at another resolution."""
import torch
import torch.nn.functional as F

from tara_h3.minimax_h3_universal_swap import _match_video_tokens


def _tokens(c, t, h, w):
    return F.normalize(torch.randn(c, t, h, w), dim=0)


def test_same_grid_is_untouched():
    ref = _tokens(128, 2, 19, 26)
    assert _match_video_tokens(ref, (2, 19, 26)) is ref


def test_guide_at_lower_resolution_matches_the_output_grid():
    # 832x608 output -> token grid 19x26; a 608x448 guide -> 14x19 (the reported crash: 26 vs 19)
    pred = _tokens(128, 2, 19, 26)
    ref = _matched = _match_video_tokens(_tokens(128, 2, 14, 19), pred.shape[1:])
    assert ref.shape == pred.shape
    assert torch.allclose(ref.norm(dim=0), torch.ones(2, 19, 26), atol=1e-4)
    cos_map = (pred * ref).sum(dim=0)
    assert cos_map.shape == (2, 19, 26)


def test_other_length_and_transposed_aspect():
    ref = _match_video_tokens(_tokens(64, 5, 26, 19), (3, 19, 28))
    assert ref.shape == (64, 3, 19, 28)


def test_a_smooth_guide_keeps_its_content():
    # the same picture at two resolutions must stay highly similar after resampling
    c, t = 16, 2
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 38), torch.linspace(0, 1, 52), indexing="ij")
    base = torch.stack([torch.sin(3 * xx + k) + torch.cos(2 * yy * (k + 1)) for k in range(c)])[:, None].repeat(1, t, 1, 1)
    hi = F.normalize(F.avg_pool2d(base, 2), dim=0)                     # 19x26
    lo = F.normalize(F.interpolate(base, size=(14, 19), mode="area"), dim=0)  # 14x19
    cos = (hi * _match_video_tokens(lo, hi.shape[1:])).sum(0)
    assert float(cos.mean()) > 0.95
