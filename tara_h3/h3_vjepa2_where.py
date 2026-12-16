"""Spatio-temporal object tracking and where-map builder for MiniMax-H3 using OWLv2 + V-JEPA 2.

Solves all three axes of video object swap without user-drawn masks:
  - Semantic (what): open-vocabulary OWLv2 detects the source noun across H3's latent frames.
  - Spatial (where): projects confident detections onto H3's (T, h, w) token grid.
  - Temporal (when / across cuts): V-JEPA 2 ViT-L intermediate layers (10, 12, 14) build an
    object-identity prototype from confident OWLv2 boxes and bridge fast-motion / occluded
    frames while keeping absent shots (e.g. cutaways without the object) at 0.
"""

from __future__ import annotations

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore
import torch
import torch.nn.functional as F
try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore

DEFAULT_VJEPA2_ID = "facebook/vjepa2-vitl-fpc64-256"
DEFAULT_OWLV2_ID = "google/owlv2-base-patch16-ensemble"
DEFAULT_LAYERS = (10, 12, 14)


def latent_of(frame_idx: int) -> int:
    """H3 VAE: per 17 pixel frames, latent frames cover 1, 4, 4, 4, 4 pixel frames."""
    q, r = divmod(frame_idx, 17)
    return q * 5 + (0 if r == 0 else (r - 1) // 4 + 1)


def latent_to_pixel_frame(t: int, num_frames: int) -> int:
    """Map an H3 latent frame index to its exact representative pixel frame index.

    H3 VAE packs 17 pixel frames into 5 latent frames with spans (1, 4, 4, 4, 4):
      r=0 -> q*17; r>0 -> [q*17 + 4*(r-1) + 1 .. q*17 + 4*r].
    """
    q, r = divmod(t, 5)
    center = q * 17 if r == 0 else q * 17 + 4 * r - 1
    return min(num_frames - 1, max(0, center))


def to_pil_frames(frames_rgb: list[Image.Image] | np.ndarray | torch.Tensor) -> list[Image.Image]:
    if isinstance(frames_rgb, torch.Tensor):
        arr = frames_rgb.detach().cpu().float().numpy()
        arr = (arr * 255.0).clip(0, 255).astype(np.uint8) if arr.max() <= 1.0 + 1e-3 else arr.clip(0, 255).astype(np.uint8)
        return [Image.fromarray(arr[i][..., :3]) for i in range(arr.shape[0])]
    if isinstance(frames_rgb, np.ndarray):
        arr = frames_rgb
        if arr.dtype != np.uint8:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8) if arr.max() <= 1.0 + 1e-3 else arr.clip(0, 255).astype(np.uint8)
        return [Image.fromarray(arr[i][..., :3]) for i in range(arr.shape[0])]
    return [im.convert("RGB") for im in frames_rgb]


def latent_frame_span(t: int, num_frames: int) -> tuple[int, int]:
    """Return inclusive ``(start_px, end_px)`` pixel frame range covered by H3 latent ``t``."""
    q, r = divmod(t, 5)
    if r == 0:
        f = min(num_frames - 1, q * 17)
        return f, f
    start = min(num_frames - 1, q * 17 + 4 * (r - 1) + 1)
    end = min(num_frames - 1, q * 17 + 4 * r)
    return start, end


_PERSON_WORDS = frozenset({"woman", "man", "girl", "boy", "person", "lady", "guy", "child", "kid", "singer", "drummer", "dancer"})


def _expand_owl_queries(query: str) -> list[str]:
    clean = query.strip().rstrip(".")
    queries = [clean]
    low = clean.lower()
    if not low.startswith(("a ", "an ", "the ")):
        queries.append(f"a {clean}")
    if any(w in _PERSON_WORDS for w in low.split()) and "a person" not in queries:
        queries.append("a person")
    return queries


def detect_owlv2_latent_grid(
    pil_frames: list[Image.Image],
    query: str,
    target_thw: tuple[int, int, int],
    *,
    model_id: str = DEFAULT_OWLV2_ID,
    threshold: float = 0.08,
    batch_size: int = 14,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run batched native ComfyUI OWLv2 on H3's representative latent frames (zero `transformers`).

    If a 4-frame latent span crosses a camera cut (large pixel jump between start and end
    frames), both endpoints are evaluated and unioned so cut-boundary objects are never missed.
    Returns ``(owl_map[T, h, w], frame_max_scores[T])`` on CPU float32.
    """
    from . import h3_native_vision as nv

    T, h, w = target_thw
    N = len(pil_frames)
    W_img, H_img = pil_frames[0].size
    side = float(max(W_img, H_img))

    eval_jobs: list[tuple[int, Image.Image]] = []
    for t in range(T):
        f0, f1 = latent_frame_span(t, N)
        if f1 > f0:
            a0 = np.asarray(pil_frames[f0].resize((64, 64)), dtype=np.float32)
            a1 = np.asarray(pil_frames[f1].resize((64, 64)), dtype=np.float32)
            if float(np.abs(a1 - a0).mean()) > 16.0:
                eval_jobs.append((t, pil_frames[f0]))
                eval_jobs.append((t, pil_frames[f1]))
                continue
        eval_jobs.append((t, pil_frames[latent_to_pixel_frame(t, N)]))

    dev, dtype = nv.get_compute_device_and_dtype(device)
    det, tok = nv.load_native_owlv2(model_id, device=dev, dtype=dtype)

    owl_map = torch.zeros((T, h, w), dtype=torch.float32)
    frame_scores = torch.zeros(T, dtype=torch.float32)
    queries = _expand_owl_queries(query)
    eff_min_thr = min(0.08, float(threshold))

    try:
        with torch.no_grad():
            ids, _ = tok.encode_batch(queries)
            text_embeds = det.encode_text(ids.to(dev))
            for s in range(0, len(eval_jobs), batch_size):
                chunk = eval_jobs[s : s + batch_size]
                batch = [im for _, im in chunk]
                pv = nv.preprocess_owlv2_images(batch, det.image_size).to(dev, dtype=dtype)
                logits, boxes = det.forward_images(pv, text_embeds)  # (B, P, Q), (B, P, 4) cxcywh
                scores = torch.sigmoid(logits).max(dim=-1).values  # (B, P)
                for b_idx, (t, _) in enumerate(chunk):
                    keep = torch.nonzero(scores[b_idx] >= eff_min_thr, as_tuple=False).flatten()
                    for idx in keep.tolist():
                        sc = float(scores[b_idx, idx].item())
                        cx, cy, bw, bh = boxes[b_idx, idx].tolist()
                        x1 = (cx - 0.5 * bw) * side
                        y1 = (cy - 0.5 * bh) * side
                        x2 = (cx + 0.5 * bw) * side
                        y2 = (cy + 0.5 * bh) * side
                        gx1 = max(0, min(w - 1, int(x1 / W_img * w)))
                        gx2 = max(gx1 + 1, min(w, int(np.ceil(x2 / W_img * w))))
                        gy1 = max(0, min(h - 1, int(y1 / H_img * h)))
                        gy2 = max(gy1 + 1, min(h, int(np.ceil(y2 / H_img * h))))
                        owl_map[t, gy1:gy2, gx1:gx2] = torch.maximum(
                            owl_map[t, gy1:gy2, gx1:gx2], torch.tensor(sc)
                        )
                        if sc > frame_scores[t].item():
                            frame_scores[t] = sc
        return owl_map, frame_scores
    finally:
        del det
        nv.release_vram()


def extract_vjepa2_features(
    frames_rgb: list[Image.Image] | np.ndarray | torch.Tensor,
    *,
    model_id: str = DEFAULT_VJEPA2_ID,
    layers: tuple[int, ...] = DEFAULT_LAYERS,
    device: str | torch.device | None = None,
    window: int = 64,
    stride: int = 32,
) -> torch.Tensor:
    """Extract per-tubelet spatially-centered, L2-normalized V-JEPA 2 patch features
    using ComfyUI's native loader (zero `transformers`, loads only up to `max(layers)`).

    Returns a CPU float32 tensor of shape ``(T_tubelets, 16, 16, D)``.
    """
    from . import h3_native_vision as nv

    pil_frames = to_pil_frames(frames_rgb)
    resized = np.stack([np.asarray(im.resize((256, 256), Image.BICUBIC)) for im in pil_frames], axis=0)
    if len(resized) % 2 == 1:
        resized = np.concatenate([resized, resized[-1:]], axis=0)
    orig_len = len(resized)
    work = (
        np.concatenate([resized, np.repeat(resized[-1:], window - orig_len, axis=0)], axis=0)
        if orig_len < window
        else resized
    )

    dev, dtype = nv.get_compute_device_and_dtype(device)
    model = nv.load_native_vjepa2(model_id, max_layer=max(layers), device=dev, dtype=dtype)
    try:
        mean = torch.tensor(nv.VJEPA2_MEAN, device=dev, dtype=dtype).view(1, 1, 3, 1, 1)
        std = torch.tensor(nv.VJEPA2_STD, device=dev, dtype=dtype).view(1, 1, 3, 1, 1)
        hidden = model.hidden_size
        tubelet = model.tubelet_size
        tubelets_per_win = window // tubelet
        grid = model.grid_size
        total_tubelets = len(work) // tubelet

        feat_sum = torch.zeros((total_tubelets, grid, grid, hidden), device=dev, dtype=torch.float32)
        feat_cnt = torch.zeros((total_tubelets, 1, 1, 1), device=dev, dtype=torch.float32)

        starts = list(range(0, max(1, len(work) - window + 1), stride))
        if starts[-1] + window < len(work):
            starts.append(len(work) - window)

        with torch.no_grad():
            for s in starts:
                clip = work[s : s + window]
                x = torch.from_numpy(clip).to(dev, dtype=dtype).permute(0, 3, 1, 2).unsqueeze(0) / 255.0
                x = (x - mean) / std
                hs_raw = model.forward_hidden_states(x, layers)
                hs = []
                for raw in hs_raw:
                    h = raw[0].view(tubelets_per_win, grid, grid, hidden).float()
                    h = F.normalize(h - h.mean(dim=(1, 2), keepdim=True), dim=-1)
                    hs.append(h)
                fused = F.normalize(sum(hs) / len(hs), dim=-1)
                ts = s // tubelet
                feat_sum[ts : ts + tubelets_per_win] += fused
                feat_cnt[ts : ts + tubelets_per_win] += 1.0

        feats = F.normalize(feat_sum / feat_cnt.clamp_min(1.0), dim=-1)
        return feats[: orig_len // tubelet].cpu()
    finally:
        del model
        nv.release_vram()


def align_to_h3_grid(
    jepa_feats: torch.Tensor,
    target_thw: tuple[int, int, int],
    num_frames: int,
) -> torch.Tensor:
    """Resample ``(T_j, G, G, D)`` V-JEPA 2 features onto H3's ``(T, h, w, D)`` latent token grid."""
    T, h, w = target_thw
    T_j = jepa_feats.shape[0]
    t_idx = [min(T_j - 1, latent_to_pixel_frame(t, num_frames) // 2) for t in range(T)]
    sampled = jepa_feats[t_idx].float()
    resized = F.interpolate(
        sampled.permute(0, 3, 1, 2),
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1)
    return F.normalize(resized, dim=-1)


def detect_latent_shot_ids(
    pil_frames: list[Image.Image],
    T: int,
    *,
    cut_threshold: float = 22.0,
) -> list[int]:
    """Assign each H3 latent frame ``t in [0, T)`` a contiguous integer shot ID.

    Detects true scene cuts on consecutive pixel frames using isolated-peak detection
    (prevents fast action / backflips / camera pans from shredding a continuous shot
    into dozens of 1-frame fake shots).
    """
    N = len(pil_frames)
    if T <= 0 or N == 0:
        return []
    if N < 3:
        return [0] * T
    px_thumbs = [np.asarray(im.resize((64, 64)), dtype=np.float32) for im in pil_frames]
    diffs = [0.0] + [float(np.abs(px_thumbs[i] - px_thumbs[i - 1]).mean()) for i in range(1, N)]
    med = float(np.median(diffs[1:])) if N > 1 else 0.0
    thr = max(float(cut_threshold), med * 3.0)
    cut_latents: set[int] = set()
    last_cut = -2
    for i in range(1, N):
        prev_d = diffs[i - 1]
        next_d = diffs[i + 1] if i + 1 < N else 0.0
        if diffs[i] > thr and diffs[i] > 2.0 * max(prev_d, next_d):
            lt = latent_of(i)
            if 2 <= lt <= T - 2 and lt - last_cut >= 2:
                cut_latents.add(lt)
                last_cut = lt
    shot_ids = []
    cur = 0
    for t in range(T):
        if t in cut_latents:
            cur += 1
        shot_ids.append(cur)
    return shot_ids


def _rgb_hist(arr: np.ndarray) -> np.ndarray:
    """L2-normalized 8x8x8 RGB color histogram (512 bins)."""
    q = (arr // 32).astype(np.int32)
    idx = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    h = np.bincount(idx.ravel(), minlength=512).astype(np.float32)
    return h / (float(np.linalg.norm(h)) + 1e-6)


def _fill_mask_holes(mask_hw: torch.Tensor) -> torch.Tensor:
    """Fill enclosed interior holes (False tokens unreachable from frame border)."""
    if not mask_hw.any():
        return mask_hw
    h, w = int(mask_hw.shape[0]), int(mask_hw.shape[1])
    grid = mask_hw.cpu().tolist()
    visited = [[False] * w for _ in range(h)]
    stack = []
    for y in range(h):
        for x in (0, w - 1):
            if not grid[y][x] and not visited[y][x]:
                visited[y][x] = True
                stack.append((y, x))
    for x in range(w):
        for y in (0, h - 1):
            if not grid[y][x] and not visited[y][x]:
                visited[y][x] = True
                stack.append((y, x))
    while stack:
        cy, cx = stack.pop()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not grid[ny][nx] and not visited[ny][nx]:
                visited[ny][nx] = True
                stack.append((ny, nx))
    filled = [[not visited[y][x] for x in range(w)] for y in range(h)]
    return torch.tensor(filled, dtype=torch.bool, device=mask_hw.device)


def fuse_owlv2_vjepa2_where_map(
    owl_map: torch.Tensor,
    owl_scores: torch.Tensor,
    jepa_feats: torch.Tensor,
    target_thw: tuple[int, int, int],
    num_frames: int,
    *,
    owl_threshold: float = 0.25,
    sim_threshold: float = 0.56,
    margin: int = 1,
    temporal_bridge: int = 6,
    shot_ids: list[int] | None = None,
    pil_frames: list[Image.Image] | None = None,
    macro_hist_threshold: float = 0.60,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float | int]]:
    """Fuse open-vocabulary OWLv2 detections with V-JEPA 2 L10-14 spatio-temporal tracking.

    - Direct semantic detections (``owl_map >= eff_owl_thr``) are always kept.
    - Within any continuous shot (same ``shot_id``) that already has a confident OWLv2
      detection, hysteresis accepts weaker OWLv2 hits (``>= low_owl_thr``) and bridges
      interior pose-turn gaps (e.g. a person turning their back) so the target never
      flickers off mid-shot, while separate cutaway shots without the object stay 0.
    - V-JEPA 2 similarity (``sim >= sim_threshold``) propagates contiguously forward and
      backward (up to ``temporal_bridge`` frames) from OWLv2 anchors to bridge fast-motion,
      fisheye, or occluded frames while stopping cleanly at 0 on cutaways.
    """
    T, h, w = target_thw
    aligned = align_to_h3_grid(jepa_feats, target_thw, num_frames)  # (T, h, w, D)

    max_owl = float(owl_scores.max().item()) if owl_scores.numel() else 0.0
    if max_owl < 0.08:
        empty = torch.zeros((T, h, w), dtype=torch.float32)
        return empty, empty, {
            "active_frames": 0,
            "total_frames": T,
            "coverage_pct": 0.0,
            "owl_frames": 0,
            "jepa_bridged_frames": 0,
            "sim_max": 0.0,
        }

    # Adaptive fallback when object has moderate OWLv2 confidence (e.g. "computer" on a laptop)
    eff_owl_thr = owl_threshold if bool((owl_scores >= owl_threshold).any().item()) else max(0.08, max_owl * 0.65)
    low_owl_thr = max(0.08, eff_owl_thr * 0.45)

    # Build V-JEPA 2 prototype from confident OWLv2 detections
    conf_thr = max(eff_owl_thr, min(0.40, max_owl * 0.7))
    conf_mask = owl_map >= conf_thr
    if int(conf_mask.sum().item()) < 4:
        conf_mask = owl_map >= max_owl * 0.5
    proto = F.normalize((aligned[conf_mask] * owl_map[conf_mask].unsqueeze(-1)).sum(dim=0), dim=-1)
    sim = (aligned * proto.view(1, 1, 1, -1)).sum(dim=-1)  # (T, h, w)

    strong_owl = (owl_scores >= eff_owl_thr).tolist()
    owl_active = list(strong_owl)
    frame_owl_thr = [eff_owl_thr] * T

    # Shot-aware hysteresis: inside a continuous shot confirmed by >=1 strong OWLv2 hit,
    # accept lower-confidence OWLv2 detections (e.g. side/back view of the same person).
    if shot_ids is not None and len(shot_ids) == T:
        confirmed_shots = {shot_ids[t] for t in range(T) if strong_owl[t]}
        for t in range(T):
            if not owl_active[t] and shot_ids[t] in confirmed_shots and float(owl_scores[t].item()) >= low_owl_thr:
                owl_active[t] = True
                frame_owl_thr[t] = low_owl_thr

    jepa_ok = [(int((sim[t] >= sim_threshold).sum().item()) >= 2) for t in range(T)]

    # Contiguous forward + backward V-JEPA 2 propagation from OWLv2 anchors
    propagated = list(owl_active)
    for direction in (range(T), range(T - 1, -1, -1)):
        steps_since_owl = temporal_bridge + 1
        prev_shot = None
        for t in direction:
            cur_shot = shot_ids[t] if (shot_ids is not None and len(shot_ids) == T) else None
            if prev_shot is not None and cur_shot != prev_shot:
                steps_since_owl = temporal_bridge + 1
            prev_shot = cur_shot
            if owl_active[t]:
                steps_since_owl = 0
            elif steps_since_owl < temporal_bridge and jepa_ok[t]:
                propagated[t] = True
                steps_since_owl += 1
            else:
                steps_since_owl = temporal_bridge + 1

    bridged = 0
    raw_masks: list[torch.Tensor] = []
    large_box_flags: list[bool] = []
    for t in range(T):
        is_large = False
        if owl_active[t]:
            box_m = owl_map[t] >= frame_owl_thr[t]
            box_cov = float(box_m.float().mean().item())
            if box_cov >= 0.12 and h >= 6 and w >= 6:
                # Zero-SAM silhouette refinement: compare each token inside the OWLv2 box
                # against the box's inner core (foreground) vs immediate outer ring / corners
                # (background + splashes) in V-JEPA 2 space so rectangular box corners stay 0.0.
                is_large = box_cov >= 0.20
                feat_t = aligned[t]  # (h, w, D)
                ys, xs = torch.where(box_m)
                y0, y1 = int(ys.min().item()), int(ys.max().item()) + 1
                x0, x1 = int(xs.min().item()), int(xs.max().item()) + 1
                bh, bw = y1 - y0, x1 - x0
                cy0 = y0 + bh // 4
                cy1 = max(cy0 + 1, y1 - bh // 4)
                cx0 = x0 + bw // 4
                cx1 = max(cx0 + 1, x1 - bw // 4)

                # Outer ring around box (2 tokens wide) captures local backdrop & water splashes
                ring_m = F.max_pool2d(box_m.float()[None, None], kernel_size=5, stride=1, padding=2)[0, 0] > 0.5
                ring_m = ring_m & (~box_m)
                bg_vecs = []
                if int(ring_m.sum().item()) >= 4:
                    bg_vecs.append(feat_t[ring_m])
                else:
                    outside = ~box_m
                    if int(outside.sum().item()) >= 2:
                        bg_vecs.append(feat_t[outside])
                    tl = feat_t[:2, :2].reshape(-1, feat_t.shape[-1])
                    tr = feat_t[:2, -2:].reshape(-1, feat_t.shape[-1])
                    tl_mean = F.normalize(tl.mean(dim=0), dim=-1)
                    tr_mean = F.normalize(tr.mean(dim=0), dim=-1)
                    if float((tl_mean * tr_mean).sum().item()) > 0.30:
                        bg_vecs.append(tl)
                        bg_vecs.append(tr)

                if bg_vecs:
                    bg_proto = F.normalize(torch.cat(bg_vecs, dim=0).mean(dim=0), dim=-1)
                    core_feats = feat_t[cy0:cy1, cx0:cx1].reshape(-1, feat_t.shape[-1])
                    fg_proto = F.normalize(core_feats.mean(dim=0), dim=-1)
                    fg_sim = (feat_t * fg_proto.view(1, 1, -1)).sum(dim=-1)
                    bg_sim = (feat_t * bg_proto.view(1, 1, -1)).sum(dim=-1)
                    # Only carve silhouette when foreground core clearly separates from outer ring
                    # (prevents eroding dark objects on dark backgrounds like black snack bags).
                    core_sep = float((fg_sim[cy0:cy1, cx0:cx1] - bg_sim[cy0:cy1, cx0:cx1]).mean().item())
                    if core_sep >= 0.15:
                        refined = _fill_mask_holes(box_m & (fg_sim >= bg_sim - 0.02))
                        min_keep = max(4, int(0.30 * float(box_m.sum().item())))
                        m = refined if int(refined.sum().item()) >= min_keep else box_m
                    else:
                        is_large = box_cov >= 0.50
                        m = box_m
                else:
                    m = box_m
            else:
                m = box_m | (sim[t] >= sim_threshold + 0.04)
        elif propagated[t]:
            m = sim[t] >= sim_threshold
            bridged += 1
        else:
            m = torch.zeros((h, w), dtype=torch.bool)
        raw_masks.append(m)
        large_box_flags.append(is_large)

    # Intra-shot gap fill: if the object is detected before AND after an un-detected gap
    # within the SAME continuous shot (no scene cut), bridge the gap so a person turning
    # their back mid-shot never reverts to the original subject.
    if shot_ids is not None and len(shot_ids) == T:
        t = 0
        while t < T:
            sid = shot_ids[t]
            s_end = t
            while s_end + 1 < T and shot_ids[s_end + 1] == sid:
                s_end += 1
            active_in_shot = [k for k in range(t, s_end + 1) if raw_masks[k].any()]
            if len(active_in_shot) >= 2:
                for a, b in zip(active_in_shot[:-1], active_in_shot[1:]):
                    if b - a <= 1:
                        continue
                    for k in range(a + 1, b):
                        # Prefer relaxed V-JEPA 2 similarity if it has support, else union/interpolate neighbors
                        relaxed = sim[k] >= (sim_threshold * 0.80)
                        if int(relaxed.sum().item()) >= 2:
                            raw_masks[k] = relaxed
                        else:
                            alpha = (k - a) / float(b - a)
                            interp = (1.0 - alpha) * raw_masks[a].float() + alpha * raw_masks[b].float()
                            raw_masks[k] = interp >= 0.35
                            if not raw_masks[k].any():
                                raw_masks[k] = raw_masks[a] | raw_masks[b]
                        bridged += 1
            t = s_end + 1

    final = torch.zeros((T, h, w), dtype=torch.float32)
    for t in range(T):
        m = raw_masks[t]
        if m.any():
            kt = m.float()[None, None]
            eff_margin = 0 if large_box_flags[t] else max(0, int(margin))
            for _ in range(eff_margin):
                kt = F.max_pool2d(kt, kernel_size=3, stride=1, padding=1)
            final[t] = (kt[0, 0] > 0.5).float()

    # Macro close-up recovery: when an undetected frame has virtually the same RGB color
    # palette as the detected object pixels (e.g. extreme macro close-up of a product label
    # filling 100% of the frame, where OWLv2 sees no object outline), mark it active while
    # keeping unrelated cutaways (e.g. countdown / different scene) strictly 0.0.
    macro_frames = 0
    if pil_frames is not None and len(pil_frames) > 0 and any(owl_active):
        obj_hists = []
        bg_hists = []
        for t in range(T):
            if owl_active[t]:
                bm = (owl_map[t] >= frame_owl_thr[t]).numpy()
                if bm.any():
                    px = latent_to_pixel_frame(t, num_frames)
                    im_arr = np.asarray(pil_frames[px].resize((w * 4, h * 4)))
                    bm_up = np.repeat(np.repeat(bm, 4, axis=0), 4, axis=1)
                    obj_hists.append(_rgb_hist(im_arr[bm_up]))
                    if (~bm_up).any():
                        bg_hists.append(_rgb_hist(im_arr[~bm_up]))
        if obj_hists:
            obj_h = np.mean(obj_hists, axis=0)
            obj_h /= float(np.linalg.norm(obj_h)) + 1e-6
            bg_h = None
            if bg_hists:
                bg_h = np.mean(bg_hists, axis=0)
                bg_h /= float(np.linalg.norm(bg_h)) + 1e-6
            for t in range(T):
                if not final[t].any():
                    px = latent_to_pixel_frame(t, num_frames)
                    f_arr = np.asarray(pil_frames[px].resize((64, 64)))
                    fh = _rgb_hist(f_arr)
                    obj_sim = float(np.dot(fh, obj_h))
                    bg_sim = float(np.dot(fh, bg_h)) if bg_h is not None else 0.0
                    if obj_sim >= macro_hist_threshold and (bg_h is None or obj_sim > bg_sim + 0.12):
                        final[t] = 1.0
                        macro_frames += 1

    active_frames = int(final.reshape(T, -1).any(dim=1).sum().item())
    stats = {
        "active_frames": active_frames,
        "total_frames": T,
        "coverage_pct": round(float(final.mean().item() * 100.0), 2),
        "owl_frames": int(sum(owl_active)),
        "jepa_bridged_frames": bridged + macro_frames,
        "sim_max": round(float(sim.max().item()), 3),
    }
    return final, sim, stats


def refine_occlusions_with_predictor(
    pil_frames: list["Image.Image"],
    where: torch.Tensor,
    model_id: str = DEFAULT_VJEPA2_ID,
    pred_threshold: float = 0.52,
    device: str | None = None,
) -> tuple[torch.Tensor, int]:
    """Optional V-JEPA 2 12-layer Predictor pass for long occlusions.

    Masks tubelets where `where` is currently empty and uses the V-JEPA 2 Predictor to
    predict their latent representations from visible tubelets. Tokens whose predicted
    representation aligns with the visible object prototype (>= pred_threshold) are
    recovered into `where`.
    """
    T, h, w = int(where.shape[0]), int(where.shape[1]), int(where.shape[2])
    active_t = where.reshape(T, -1).any(dim=1)
    n_act = int(active_t.sum().item())
    if n_act == 0 or n_act == T or len(pil_frames) < 4:
        return where, 0

    from . import h3_native_vision as _NV

    dev, dtype = _NV.get_compute_device_and_dtype(device)
    enc, enc_ln, pred = _NV.load_native_vjepa2_with_predictor(model_id, device=dev, dtype=dtype)
    try:
        n_px = len(pil_frames)
        idx = np.linspace(0, n_px - 1, 16).astype(int)
        arr = np.stack([np.asarray(pil_frames[i].resize((256, 256)), dtype=np.float32) / 255.0 for i in idx], axis=0)
        t_vid = torch.from_numpy(arr).permute(0, 3, 1, 2)  # [16, 3, 256, 256]
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        vid = ((t_vid - mean) / std).unsqueeze(0).to(device=dev, dtype=dtype)

        with torch.no_grad():
            hs = enc.forward_hidden_states(vid, target_layers=(len(enc.layer),))
            h_full = enc_ln(hs[0])  # [1, 8*256, 1024]
            pos_t, pos_h, pos_w = enc._pos_ids(h_full.shape[1], dev)

            # Map `where` [T, h, w] -> [8, 16, 16]
            w_idx = torch.linspace(0, T - 1, 8).long()
            w_8 = F.interpolate(where[w_idx][:, None].float(), size=(16, 16), mode="bilinear", align_corners=False)[:, 0]
            w_8_bin = (w_8 >= 0.35).to(dev)  # [8, 16, 16]
            vis_tube = w_8_bin.reshape(8, -1).any(dim=1)  # [8]
            if bool(vis_tube.all()) or not bool(vis_tube.any()):
                return where, 0

            h_grid = h_full[0].view(8, 16, 16, -1).float()
            obj_vecs = h_grid[w_8_bin]
            if obj_vecs.numel() == 0:
                return where, 0
            obj_proto = F.normalize(obj_vecs.mean(dim=0, keepdim=True), dim=-1)[0]  # [1024]

            is_ctx = vis_tube[pos_t]
            is_tgt = ~is_ctx
            tgt_pred = pred(
                h_full[:, is_ctx],
                (pos_t[is_ctx], pos_h[is_ctx], pos_w[is_ctx]),
                (pos_t[is_tgt], pos_h[is_tgt], pos_w[is_tgt]),
            )[0].float()
            h_tgt_obs = h_full[0, is_tgt].float()

            # Two-signal Predictor recovery:
            # 1) pred_sim: where the 12-layer Predictor imagines the visible object moves (handles occlusions)
            # 2) obs_sim: where observed V-JEPA 2 features still match the object (handles motion blur / clothing shifts)
            pred_sim = F.cosine_similarity(tgt_pred, obj_proto.unsqueeze(0), dim=-1)  # [N_tgt]
            obs_sim = F.cosine_similarity(h_tgt_obs, obj_proto.unsqueeze(0), dim=-1)  # [N_tgt]
            fused_sim = 0.5 * pred_sim + 0.5 * obs_sim

            # Build recovered mask on the 8x16x16 grid for empty tubelets using both
            # absolute threshold and per-tubelet saliency (stands out >1.6 std above frame background)
            rec_8 = torch.zeros((8, 16, 16), dtype=torch.float32, device=dev)
            tgt_t = pos_t[is_tgt]
            tgt_h = pos_h[is_tgt]
            tgt_w = pos_w[is_tgt]
            for ti in range(8):
                if vis_tube[ti]:
                    continue
                sel = tgt_t == ti
                if not bool(sel.any()):
                    continue
                fs = fused_sim[sel]
                ps = pred_sim[sel]
                mu = fs.mean()
                sd = fs.std().clamp(min=1e-4)
                z = (fs - mu) / sd
                # Require either strong direct predictor match OR strong localized fused peak
                hit = (ps >= float(pred_threshold)) | ((fs >= float(pred_threshold) - 0.10) & (z >= 1.6))
                if int(hit.sum().item()) >= 4:
                    rec_8[ti, tgt_h[sel][hit], tgt_w[sel][hit]] = 1.0

            print(
                f"[TARA-H3 Predictor] empty_tubes={int((~vis_tube).sum())}/8, "
                f"pred_max={float(pred_sim.max().item()):.3f}, obs_max={float(obs_sim.max().item()):.3f}, "
                f"fused_max={float(fused_sim.max().item()):.3f}, rec_tokens={int(rec_8.sum().item())}",
                flush=True,
            )

            # Map back to [T, h, w] ONLY on currently empty latent frames
            rec_full = F.interpolate(
                rec_8[None, None],
                size=(T, h, w),
                mode="nearest",
            )[0, 0].cpu()
            out = where.clone()
            recovered_frames = 0
            for t in range(T):
                if not active_t[t] and (rec_full[t] >= 0.5).any():
                    out[t] = (rec_full[t] >= 0.5).float()
                    recovered_frames += 1
            return out, recovered_frames
    finally:
        del enc, enc_ln, pred
        _NV.release_vram()
