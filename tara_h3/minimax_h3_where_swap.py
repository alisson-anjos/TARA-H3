"""Where-swap: swap a person, an object or a background in a reference video with H3 Ref2VA + TARA, CFG 1, no drawn mask.

1. TARA H3 Swap Prompt writes the binding lines that make H3 swap (found by ablation: "<Subject 1> is NEW in <Picture 1>"
   + "<Subject 1> replaces OLD of <Video 1>"), and returns the description of what leaves as the "where" prompt.
2. TARA H3 Where Probe + one sampling step with the where prompt: at step 0 each reference-video token's softmax
   probability on the where words is read in every block (H3's own grounding; Mask Fields-style block scoring).
3. TARA H3 Where Map turns those maps into one 0/1 map per reference-video token: top blocks by figure/ground separation,
   one-piece share and frame-to-frame overlap, grown along H3's own neighbour key affinities, made stable per shot,
   widened by a margin.
4. TARA H3 Where Control: during the first sampling steps the output rows read the reference video's keys and values
   pulled toward their mean inside that map only, so H3 keeps the old subject's place, pose and timing but not its look
   (no leftover hair or clothes). Nothing is pasted back and nothing is drawn: the map is only a weight inside attention.
"""
import math
import os

import numpy as np
import torch

from . import minimax_h3_temporal_fast as fast

LAST = 64           # text rows kept per block by the probe (the where words are at the end of the probe prompt)
GROW_BLOCK = 20     # block whose reference-video key affinities steer the growth of the map
ARTICLES = ("the ", "a ", "an ")

_ST = {"probe": None, "control": None}
_BACKEND_HINT = 'Set attention_backend to "sage partitions" (or "flash partitions") in the TARA H3 Temporal Alignment node: the fused backends (auto, sage fused, kitchen) do not run the attention these nodes act on.'


# ---- attention hook ---------------------------------------------------------------------------------------------------

def _spread(x, delta, w):
    """pull the region's tokens toward the region's mean (GRAG/DCAG-style): delta 1 = unchanged, 0 = all equal"""
    ww = w[None, None, :, None]
    m = (x * ww).sum(2, keepdim=True) / ww.sum(2, keepdim=True).clamp_min(1e-6)
    return x + ww * ((m + (x - m) * delta) - x)


def _hold_scene(out, q, k, v, sa, sb, ta, tb, w, thw, bias):
    """Output tokens outside the where map read the SAME frame of the reference video with an extra logit bias:
    softmax weight of those keys x e^bias, i.e. merge the row's attention with its own-frame reference attention
    at log(e^bias - 1). The row's normalizer is taken from plain attention (TARA's own bias is not in it)."""
    T, hh, ww = thw; hw = hh * ww
    B, H, N, D = q[:, :, ta:tb].shape
    if N != T * hw:
        return out
    idx = (w < 0.5).nonzero().flatten()
    if idx.numel() == 0:
        return out
    qo = q[:, :, ta:tb].contiguous()
    lse = fast.flash_with_lse(qo, k, v)[1].float()
    fold = lambda x: x.reshape(B, H, T, hw, D).permute(0, 2, 1, 3, 4).reshape(B * T, H, hw, D).contiguous()
    o, l = fast.flash_with_lse(fold(qo), fold(k[:, :, sa:sb]), fold(v[:, :, sa:sb]))
    o = o.reshape(B, T, H, hw, D).permute(0, 2, 1, 3, 4).reshape(B, H, N, D)
    l = l.float().reshape(B, T, H, hw).permute(0, 2, 1, 3).reshape(B, H, N)
    merged, _ = fast.merge(out[:, :, ta:tb], lse, o, l + math.log(math.expm1(bias)))
    out[:, :, ta + idx] = merged[:, :, idx].to(out.dtype)
    return out


def _install():
    if getattr(fast, "_tara_where", False):
        return
    previous = fast.attention

    def attention(q, k, v, plan, flash=fast.flash_with_lse, **kw):
        sa, sb = plan.source_start, plan.source_stop
        p = _ST["probe"]
        if p is not None and p["on"]:
            i = p["block"]; p["block"] += 1
            t = p["text"]; n = min(LAST, t)
            qs = q[:, :, sa:sb]
            lse = fast.flash_with_lse(qs.contiguous(), k, v)[1].float()
            lg = torch.matmul(qs.float(), k[:, :, t - n:t].float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
            p["maps"][i] = torch.exp(lg - lse[..., None]).mean(1)[0].half().cpu()          # N, n
            if i == GROW_BLOCK:
                T, hh, ww = p["thw"]
                kk = torch.nn.functional.normalize(k[0, :, sa:sb].float().permute(1, 0, 2).reshape(T, hh, ww, -1), dim=-1)
                p["aff"] = {"right": (kk[:, :, 1:] * kk[:, :, :-1]).sum(-1).cpu(), "down": (kk[:, 1:] * kk[:, :-1]).sum(-1).cpu(),
                            "next": (kk[1:] * kk[:-1]).sum(-1).cpu()}
        c = _ST["control"]
        if c is None or not (c["on"] or c["scene_on"]):
            return previous(q, k, v, plan, flash=flash, **kw)
        c["calls"] += 1
        w = c["w"].to(k.device, torch.float32)
        if w.numel() != sb - sa:
            raise RuntimeError(f"TARA where map has {w.numel()} tokens, the reference video has {sb - sa}: build the map from the same video and size")
        k0, v0 = k, v
        if c["on"]:
            k, v = k.clone(), v.clone()
            k[:, :, sa:sb] = _spread(k0[:, :, sa:sb].float(), c["key"], w).to(k.dtype)
            v[:, :, sa:sb] = _spread(v0[:, :, sa:sb].float(), c["value"], w).to(v.dtype)
        out = previous(q, k, v, plan, flash=flash, **kw)
        ta, tb = plan.target_start, plan.target_stop
        if c["on"]:
            for lo, hi in ((0, ta), (tb, q.shape[2])):     # only the output rows read the softened reference
                if hi > lo:
                    out[:, :, lo:hi] = flash(q[:, :, lo:hi].contiguous(), k0, v0)[0]
        if c["scene_on"] and c["scene"] > 0 and tb - ta == sb - sa:
            out = _hold_scene(out, q, k0, v0, sa, sb, ta, tb, w, c["thw"], c["scene"])
        return out

    fast.attention = attention
    fast._tara_where = True


def _layout(args):
    p = args["c"].get("minimax_payload") or {}
    lay = p.get("layout")
    if lay is None:
        raise RuntimeError("TARA where nodes need the MiniMax H3 Ref2VA conditioning (no layout found)")
    va, vb, _ = next(x for x in lay.segments if x[2] == "video")
    pos = lay.position_ids
    T = len(torch.unique_consecutive(pos[va:vb, 0])); hw = (vb - va) // T
    hh = len(torch.unique(pos[va:va + hw, 1]))
    text = next(b for a, b, kind in lay.segments if kind == "text")
    return (T, hh, hw // hh), text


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


def _call(prev, fn, args):
    return prev(fn, args) if prev else fn(args["input"], args["timestep"], **args["c"])


# ---- map building -----------------------------------------------------------------------------------------------------

def _otsu(x):
    """figure/ground split: (between-class variance / total variance, threshold, foreground share)"""
    x = np.sort(x.ravel()); n = len(x); c = np.cumsum(x); tot = c[-1]; best, thr, area = 0.0, x[0], 0.0
    for i in range(n // 50, n - n // 50, max(1, n // 400)):
        w0 = (i + 1) / n; m0 = c[i] / (i + 1); m1 = (tot - c[i]) / (n - i - 1)
        b = w0 * (1 - w0) * (m0 - m1) ** 2
        if b > best:
            best, thr, area = b, x[i], 1 - w0
    return best / (x.var() + 1e-12), thr, area


def _block_score(m):
    from scipy.ndimage import label
    mm = m / (m.max() + 1e-12); s, thr, area = _otsu(mm)
    prior = 1.0 if area <= 0.5 else max(0.0, 1 - (area - 0.5) * 2)
    fg = mm > thr; comp, iou = [], []
    for t in range(len(m)):
        lab, n = label(fg[t])
        if n:
            comp.append(np.bincount(lab.ravel())[1:].max() / fg[t].sum())
        if t and (fg[t] | fg[t - 1]).any():
            iou.append((fg[t] & fg[t - 1]).sum() / (fg[t] | fg[t - 1]).sum())
    return s * prior * (np.mean(comp) if comp else 0) * (np.mean(iou) if iou else 0)


def _grow(s, aff, lam=4.0, tau=0.1, it=200):
    """attention-conductance diffusion (Mask Fields): (1 + lam sum c) u = s + lam sum c u_neighbour, Jacobi"""
    cr = np.exp((aff["right"].numpy() - 1) / tau); cd = np.exp((aff["down"].numpy() - 1) / tau); cn = np.exp((aff["next"].numpy() - 1) / tau)
    u = s.copy()
    for _ in range(it):
        num = s.copy(); den = np.ones_like(s)
        num[:, :, 1:] += lam * cr * u[:, :, :-1]; den[:, :, 1:] += lam * cr
        num[:, :, :-1] += lam * cr * u[:, :, 1:]; den[:, :, :-1] += lam * cr
        num[:, 1:] += lam * cd * u[:, :-1]; den[:, 1:] += lam * cd
        num[:, :-1] += lam * cd * u[:, 1:]; den[:, :-1] += lam * cd
        num[1:] += lam * cn * u[:-1]; den[1:] += lam * cn
        num[:-1] += lam * cn * u[1:]; den[:-1] += lam * cn
        u = num / den
    return u


def _latent_of(f):
    """H3 VAE: per 17 pixel frames, latent frames of 1, 4, 4, 4, 4 pixel frames"""
    q, r = divmod(f, 17)
    return q * 5 + (0 if r == 0 else (r - 1) // 4 + 1)


def _detect_shot_cuts_multicue(images):
    """Multi-cue training-free shot boundary detector (pure PyTorch, ~50-100 ms, 0 VRAM).

    Combines 4 motion-robust cues matching V-JEPA 2 & DIS optical flow on real clips:
      1. Shift-invariant coarse luminance correlation (immune to fast handheld pans)
      2. Coarse Sobel gradient correlation
      3. Edge Change Ratio (ECR, catches studio cuts on identical solid backdrops)
      4. 3x3 spatial-grid 6x6x6 Hellinger RGB histogram
    Returns 1-based pixel frame indices where new shots start.
    """
    if images is None or len(images) < 3:
        return []
    import torch.nn.functional as F

    N, H0, W0 = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    stride = max(1, int(((H0 * W0) / 32768.0) ** 0.5))
    sub = images[:, ::stride, ::stride, :3].permute(0, 3, 1, 2).float()
    if float(sub.max()) > 1.5:
        sub = sub / 255.0
    scale = (8192.0 / max(1, int(sub.shape[2]) * int(sub.shape[3]))) ** 0.5
    H = max(32, int(round(sub.shape[2] * scale / 8.0)) * 8)
    W = max(32, int(round(sub.shape[3] * scale / 8.0)) * 8)
    x = F.interpolate(sub, size=(H, W), mode="area").clamp(0.0, 1.0)
    Y = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    ys = F.avg_pool2d(Y[:, None], 3, 1, 1)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    gmag = torch.sqrt(F.conv2d(ys, kx, padding=1) ** 2 + F.conv2d(ys, ky, padding=1) ** 2 + 1e-8)
    gh, gw = max(12, H // 4), max(12, W // 4)
    yc = F.interpolate(Y[:, None], size=(gh, gw), mode="area")
    yc_flat = yc.reshape(N, -1)
    ycz = F.normalize(yc_flat - yc_flat.mean(1, keepdim=True), dim=1, eps=1e-6)
    em_c = F.interpolate(gmag, size=(gh, gw), mode="area").reshape(N, -1)
    em_cz = F.normalize(em_c - em_c.mean(1, keepdim=True), dim=1, eps=1e-6)
    q_r = (x[:, 0] * 5.99).long().clamp(0, 5)
    q_g = (x[:, 1] * 5.99).long().clamp(0, 5)
    q_b = (x[:, 2] * 5.99).long().clamp(0, 5)
    cy = (torch.arange(H) * 3 // H).view(1, H, 1)
    cx = (torch.arange(W) * 3 // W).view(1, 1, W)
    full_idx = (cy * 3 + cx) * 216 + (q_r * 36 + q_g * 6 + q_b)
    hist3 = torch.zeros((N, 9 * 216), dtype=torch.float32)
    hist3.scatter_add_(1, full_idx.reshape(N, -1), torch.ones((N, H * W), dtype=torch.float32))
    h3v = hist3.view(N, 9, 216)
    hist3 = torch.sqrt(h3v / h3v.sum(2, keepdim=True).clamp_min(1.0)).reshape(N, -1) / 3.0
    l1_adj = (x[1:] - x[:-1]).abs().mean((1, 2, 3)) * 255.0

    K = 3
    scores = np.zeros(N - 1, dtype=np.float32)
    cands = []
    for i in range(N - 1):
        if float(l1_adj[i]) < 10.0:
            continue
        i0, i1 = max(0, i - K), i + 1
        j0, j1 = i + 1, min(N, i + 2 + K)
        min_z = 1.0 - float((ycz[i0:i1] @ ycz[j0:j1].T).max())
        min_ez = 1.0 - float((em_cz[i0:i1] @ em_cz[j0:j1].T).max())
        min_h = 1.0 - float((hist3[i0:i1] @ hist3[j0:j1].T).max())
        ps = 0.40 * min_z + 0.35 * min_ez + 0.25 * min_h
        scores[i] = ps
        if float(l1_adj[i]) >= 12.0 and ps >= 0.22:
            cands.append(i)

    if cands:
        cand_frames = sorted({f for i in cands for f in range(max(0, i - 1), min(N, i + 3))})
        cf_map = {f: idx for idx, f in enumerate(cand_frames)}
        cf_t = torch.tensor(cand_frames, dtype=torch.long)
        gm_sub = gmag[cf_t]
        ethr = (gm_sub.mean((2, 3), keepdim=True) * 1.8).clamp_min(0.10)
        emask = (gm_sub > ethr).float()
        emask[:, :, :2, :] = 0
        emask[:, :, -2:, :] = 0
        emask[:, :, :, :2] = 0
        emask[:, :, :, -2:] = 0
        edil = F.max_pool2d(emask, kernel_size=7, stride=1, padding=3) > 0.5
        eb = emask > 0.5
        yc_sub = yc[cf_t, 0]
        r_pad = 3
        yc_pad = F.pad(yc_sub.unsqueeze(1), (r_pad, r_pad, r_pad, r_pad), mode="replicate")[:, 0]
        a_full = yc_sub - yc_sub.mean((1, 2), keepdim=True)
        a_full = a_full / (a_full.pow(2).sum((1, 2), keepdim=True).sqrt() + 1e-6)
        shifts = []
        for dy in range(-r_pad, r_pad + 1):
            for dx in range(-r_pad, r_pad + 1):
                p = yc_pad[:, r_pad + dy : r_pad + dy + gh, r_pad + dx : r_pad + dx + gw]
                pm = p - p.mean((1, 2), keepdim=True)
                shifts.append(pm / (pm.pow(2).sum((1, 2), keepdim=True).sqrt() + 1e-6))
        b_shifts = torch.stack(shifts, dim=1)
        for i in cands:
            i0, i1 = max(0, i - K), i + 1
            j0, j1 = i + 1, min(N, i + 2 + K)
            min_ez = 1.0 - float((em_cz[i0:i1] @ em_cz[j0:j1].T).max())
            min_h = 1.0 - float((hist3[i0:i1] @ hist3[j0:j1].T).max())
            WL2 = [cf_map[f] for f in range(max(0, i - 1), i + 1)]
            WR2 = [cf_map[f] for f in range(i + 1, min(N, i + 3))]
            sh_max = -1.0
            ecr_min = 1.0
            for a in WL2:
                sims = (a_full[a : a + 1, None] * b_shifts[WR2]).sum((-2, -1)).max().item()
                sims2 = (a_full[WR2, None] * b_shifts[a : a + 1]).sum((-2, -1)).max().item()
                sh_max = max(sh_max, sims, sims2)
                ea2 = eb[a, 0]
                sa2 = max(1, int(ea2.sum()))
                for b in WR2:
                    eb2 = eb[b, 0]
                    sb2 = max(1, int(eb2.sum()))
                    r1 = 1.0 - float((eb2 & edil[a, 0]).sum()) / sb2
                    r2 = 1.0 - float((ea2 & edil[b, 0]).sum()) / sa2
                    ecr_min = min(ecr_min, max(r1, r2))
            scores[i] = 0.30 * (1.0 - sh_max) + 0.25 * min_ez + 0.25 * ecr_min + 0.20 * min_h

    half_w = 14
    cuts = []
    for i in cands:
        s = float(scores[i])
        if s < 0.38:
            continue
        if (i > 0 and scores[i - 1] > s) or (i + 1 < N - 1 and scores[i + 1] > s):
            continue
        w0 = max(0, min(i - half_w, (N - 1) - (2 * half_w + 1)))
        w1 = min(N - 1, w0 + 2 * half_w + 1)
        neigh = [float(scores[j]) for j in range(w0, w1) if abs(j - i) >= 2]
        neigh_s = sorted(neigh, reverse=True)
        ref3 = neigh_s[2] if len(neigh_s) >= 3 else (neigh_s[-1] if neigh_s else 0.05)
        if s >= 0.65 or (s >= 0.40 and s / max(0.06, ref3) >= 1.45):
            cuts.append(i + 1)
    return cuts


def _shot_starts(images, T):
    """Latent frames where a shot starts using multi-cue motion-robust shot boundary detection."""
    if images is None or len(images) < 3:
        return [0]
    cuts = _detect_shot_cuts_multicue(images)
    # Require at least 2 latent frames per shot so an opening I-frame (0-0) or
    # single-latent transition is never isolated from its scene context.
    raw_starts = sorted({_latent_of(c) for c in cuts if 2 <= _latent_of(c) < T})
    starts = [0]
    for s in raw_starts:
        if s - starts[-1] >= 2 and T - s >= 2:
            starts.append(s)
    return starts


_TOKENIZER = []


def _count_tokens(text):
    if not _TOKENIZER:
        from transformers import AutoTokenizer
        import comfy.text_encoders.llama as llama   # ComfyUI ships the Qwen tokenizer files H3's encoder uses
        _TOKENIZER.append(AutoTokenizer.from_pretrained(os.path.join(os.path.dirname(llama.__file__), "qwen25_tokenizer")))
    return len(_TOKENIZER[0](text)["input_ids"])


def build_map(probe, where_prompt, images=None, margin=1, top_blocks=3, shot_share=0.25):
    from scipy.ndimage import binary_dilation
    if not probe.get("maps"):
        raise RuntimeError("TARA where probe captured nothing. " + _BACKEND_HINT)
    T, h, w = probe["thw"]
    text = where_prompt.strip()
    n = min(_count_tokens(text), LAST)
    skip = 1 if text.lower().startswith(ARTICLES) else 0
    maps = {b: m.float()[:, -n + skip:].sum(1).view(T, h, w).numpy() for b, m in probe["maps"].items()}
    scored = sorted(((_block_score(m), b) for b, m in maps.items() if b >= 4), reverse=True)[:top_blocks]
    seed = np.mean([maps[b] / (np.quantile(maps[b], 0.99) + 1e-12) for _, b in scored], 0)
    seed = np.clip(seed / (np.quantile(seed, 0.99) + 1e-12), 0, 1).astype(np.float32)
    u = _grow(seed, probe["aff"]) if probe.get("aff") else seed
    _, thr, _ = _otsu(u / (u.max() + 1e-12))
    m = u / (u.max() + 1e-12) > thr
    m = np.stack([binary_dilation(x, np.ones((3, 3))) for x in m])
    starts = _shot_starts(images, T); bounds = starts + [T]
    for a, b in zip(bounds[:-1], bounds[1:]):     # a token on in >= shot_share of a shot's frames is on for the whole shot
        m[a:b] |= (m[a:b].mean(0) >= shot_share)[None]
    if margin > 1:
        m = np.stack([binary_dilation(x, np.ones((3, 3)), iterations=margin - 1) for x in m])
    fr = m.reshape(T, -1).mean(1) * 100
    info = (f"where map: {m.mean() * 100:.0f}% of the reference-video tokens (per frame {fr.min():.0f}-{fr.max():.0f}%), "
            f"blocks {[b for _, b in scored]}, shots start at latent frames {starts}, {n - skip} where tokens")
    return torch.from_numpy(m.astype(np.float32)), info


def preview(where, images):
    """the source frames, dimmed outside the where map"""
    T, h, w = where.shape
    idx = [min(len(images) - 1, max(0, 4 * t - 3)) for t in range(T)]
    fr = images[idx][..., :3]
    m = torch.nn.functional.interpolate(where[:, None], size=fr.shape[1:3], mode="nearest")[:, 0, ..., None]
    return fr * (0.25 + 0.75 * m) + torch.tensor([0.0, 0.25, 0.0]) * m * 0.5


# ---- nodes ------------------------------------------------------------------------------------------------------------

def swap_prompt(mode, new, old, keep="", picture=1):
    new, old, keep = new.strip().rstrip("."), old.strip().rstrip("."), keep.strip().rstrip(".")
    P, S = f"<Picture {picture}>", f"<Subject {picture}>"
    stay = f" {keep[0].upper() + keep[1:]} {'stays' if ' and ' not in keep else 'stay'} exactly as in <Video 1> in every shot." if keep else ""
    if mode == "person":
        return (f"character_swap:\nsubject_definitions:\n<Video 1> is the source video: the performance, the scene and the camera come from <Video 1>.\n"
                f"{S} is {new} in {P}; preserve the face, hair, skin tone, body proportions and clothing exactly as in {P}.\n"
                f"{S} replaces only {old} of <Video 1>, in the same place, at the same scale.{stay}\n\n"
                f"summary:\n[video editing + character replacement] Replace {old} in <Video 1> with {S}, {new} from {P}. "
                f"{S} follows the same pose, gaze, facial expression and movement at the same moments. "
                f"Everything else stays exactly as in <Video 1>{': ' + keep + ',' if keep else ':'} the scene, lighting and camera, every shot and cut.\n\n"
                f"detailed_description:\n[All shots] The same shots as <Video 1>. Wherever {old} was, {new} is there instead, lit like the scene. "
                f"Do not copy the backdrop of {P}.\n\noverall_soundscape:\nSame as <Video 1>.")
    if mode == "background":
        return (f"background_swap:\nsubject_definitions:\n<Video 1> is the source video: every person, their performance, position and the camera come from <Video 1>.\n"
                f"{S} is {new} in {P}; it becomes the environment behind the people.\n\n"
                f"summary:\n[video editing + background replacement] Replace the background of <Video 1>{', ' + old + ',' if old else ''} with {new} from {P}. "
                f"The people stay exactly as in <Video 1>: identity, clothing, pose, expression, movement and timing, every shot and cut. "
                f"The new environment follows the camera framing of each shot.\n\noverall_soundscape:\nSame as <Video 1>.")
    return (f"object_swap:\nsubject_definitions:\n<Video 1> is the source video: the action, the scene and the camera come from <Video 1>.\n"
            f"{S} is {new} in {P}.\n{S} replaces every {old} of <Video 1>. No {old} is left in any shot.{stay}\n\n"
            f"summary:\n[video editing + object replacement] Replace every {old} in <Video 1> with {S}, {new} from {P}. "
            f"Everything else stays exactly as in <Video 1>.")


class TARAH3SwapPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mode": (["person", "object", "background"], {"default": "person"}),
            "new": ("STRING", {"default": "the young woman with long pink hair and thin round glasses", "tooltip": "What comes in, as seen in the picture."}),
            "old": ("STRING", {"default": "the woman with black hair and bangs in the white shirt",
                               "tooltip": "What leaves, SHORT: enough to tell who it is ('the man in the striped shirt'). A long description here can stop the swap. Object: the noun in singular ('drink can')."}),
            "where": ("STRING", {"default": "the woman with long black hair down to her shoulders and bangs, wearing a white shirt and a grey vest",
                                 "multiline": True, "tooltip": "What leaves, COMPLETE (hair, clothes, accessories): these words find it in the video. Empty = use 'old'."}),
            "keep": ("STRING", {"default": "", "tooltip": "Optional: who or what must not change."}),
            "picture": ("INT", {"default": 1, "min": 1, "max": 8}),
        }}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("swap_prompt", "where_prompt")
    FUNCTION = "build"
    CATEGORY = "TARA-H3/where swap"

    def build(self, mode, new, old, keep, picture, where=""):
        where = (where.strip() or old.strip()).rstrip(".")
        if mode == "background" and not where:
            where = "the background"
        return swap_prompt(mode, new, old, keep, picture), where


class TARAH3WhereProbe:
    """Patch for ONE sampling step run with the where prompt: records each reference-video token's attention on its words."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}
    RETURN_TYPES = ("MODEL", "TARA_WHERE_PROBE")
    RETURN_NAMES = ("model", "probe")
    FUNCTION = "apply"
    CATEGORY = "TARA-H3/where swap"

    def apply(self, model):
        _install()
        m = model.clone(); prev = m.model_options.get("model_function_wrapper"); step = _StepCounter()
        probe = {"on": False, "maps": {}, "aff": None, "block": 0, "text": 0, "thw": None}

        def wrapper(fn, args):
            n = step(args)
            thw, text = _layout(args)
            if n == 0:
                probe.update(on=True, block=0, text=text, thw=thw, maps={}, aff=None)
            _ST["probe"] = probe
            try:
                return _call(prev, fn, args)
            finally:
                probe["on"] = False
                _ST["probe"] = None
        m.set_model_unet_function_wrapper(wrapper)
        return (m, probe)


class TARAH3WhereMap:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "probe": ("TARA_WHERE_PROBE",),
            "after": ("LATENT", {"tooltip": "The probe sampler's output: only makes this node run after it."}),
            "where_prompt": ("STRING", {"forceInput": True}),
            "images": ("IMAGE", {"tooltip": "The reference video frames: shot cuts and the preview."}),
            "margin": ("INT", {"default": 1, "min": 1, "max": 6, "tooltip": "Tokens (32 px) added around the map. 1 keeps more of the scene; 2 covers loose hair and clothes."}),
        }}
    RETURN_TYPES = ("TARA_WHERE", "IMAGE", "STRING")
    RETURN_NAMES = ("where", "preview", "info")
    FUNCTION = "build"
    CATEGORY = "TARA-H3/where swap"

    def build(self, probe, after, where_prompt, images, margin):
        m, info = build_map(probe, where_prompt, images, margin)
        print(f"[TARA where] {info}", flush=True)
        return (m, preview(m, images), info)


class TARAH3WhereControl:
    """Attention-only: inside the where map, the output rows read the reference video's keys and values pulled toward
    their mean, during the first steps. The old subject's place and motion stay; its look (hair, clothes) is not copied."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "where": ("TARA_WHERE",),
            "value": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "1 = unchanged, lower = less of the old look."}),
            "key": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "1 = unchanged, lower = the old subject's tokens are found less precisely."}),
            "steps": ("STRING", {"default": "0-2", "tooltip": "Sampling steps (from 0) that read the softened reference."}),
            "scene": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 6.0, "step": 0.25, "tooltip": "Outside the map, extra attention (logit bias) on the same frame of the reference video: holds the background and the light. 0 = off."}),
            "scene_steps": ("STRING", {"default": "0-5", "tooltip": "Sampling steps that hold the scene."}),
        }}
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "TARA-H3/where swap"

    def apply(self, model, where, value, key, steps, scene=3.0, scene_steps="0-5"):
        _install()
        rng = lambda x: tuple(int(y) for y in x.replace(" ", "").split("-")) if "-" in x else (int(x),) * 2
        (lo, hi), (slo, shi) = rng(steps), rng(scene_steps)
        thw = tuple(where.shape)
        m = model.clone(); prev = m.model_options.get("model_function_wrapper"); step = _StepCounter()
        w = where.flatten().float()

        def wrapper(fn, args):
            n = step(args)
            c = _ST["control"] = {"on": lo <= n <= hi, "w": w, "value": value, "key": key, "thw": thw, "calls": 0,
                                  "scene": scene, "scene_on": scene > 0 and slo <= n <= shi}
            try:
                out = _call(prev, fn, args)
            finally:
                _ST["control"] = None
            if (c["on"] or c["scene_on"]) and c["calls"] == 0:
                raise RuntimeError("TARA where control did not run. " + _BACKEND_HINT)
            return out
        m.set_model_unet_function_wrapper(wrapper)
        return (m,)


class TARAH3FitVideo:
    """Resize the reference video to a target size in megapixels, keeping its aspect ratio, with sides on the H3 token grid,
    and cut it to H3's 17k+5 frame grid. Outputs the frames and the width, height and length for the H3 nodes."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "megapixels": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 4.0, "step": 0.01, "tooltip": "Target area: 0.5 = about 960x528 for 16:9."}),
            "multiple": ("INT", {"default": 32, "min": 16, "max": 128, "step": 16, "tooltip": "Width and height are multiples of this (32 = one H3 token)."}),
        }}
    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT")
    RETURN_NAMES = ("images", "width", "height", "length")
    FUNCTION = "fit"
    CATEGORY = "TARA-H3/where swap"

    def fit(self, images, megapixels, multiple):
        import comfy.utils
        n, h0, w0 = images.shape[:3]
        scale = math.sqrt(megapixels * 1e6 / (w0 * h0))
        w = max(multiple, int(round(w0 * scale / multiple)) * multiple)
        h = max(multiple, int(round(h0 * scale / multiple)) * multiple)
        length = n if n < 5 else (n - 5) // 17 * 17 + 5       # H3 snaps lengths up to 17k+5: cut down so the reference fits
        x = images[:length].movedim(-1, 1)
        x = comfy.utils.common_upscale(x, w, h, "lanczos" if w * h < w0 * h0 else "bicubic", "center").movedim(1, -1).clamp(0, 1)
        print(f"[TARA where] fit video: {w0}x{h0}x{n} -> {w}x{h}x{length} ({w * h / 1e6:.2f} MP)", flush=True)
        return (x, w, h, length)


class TARAH3ShotIsolation:
    """Camera cuts found in the reference video (sharp local peaks of the frame difference) become shots: each generated
    frame reads the generated video only inside its own shot (others at weight `cross`). Without it, H3 can turn a later
    shot into the picture itself (its backdrop and pose)."""

    DESCRIPTION = (
        "Detects camera cuts in <Video 1> and isolates self-attention per shot so later scenes do not bleed into each other.\n\n"
        "Tips:\n"
        "• Multi-scene commercials with hard cuts: keep cross = 0.30 (default).\n"
        "• Continuous single-shot videos or if early frames leak <Picture 1>'s background: set cross = 1.0 (off)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Model patched by TARAH3TemporalAlignment (and optionally LFH3LocalMassControl)."}),
            "images": ("IMAGE", {"tooltip": "The reference video frames (after TARAH3FitVideo)."}),
            "cross": (
                "FLOAT",
                {
                    "default": 0.3,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": (
                        "Cross-shot attention weight: 0.0 = fully isolated shots, 0.30 = default for multi-scene videos, "
                        "1.0 = off. Tip: Set 1.0 on single-shot videos or if the first frames copy <Picture 1>'s backdrop."
                    ),
                },
            ),
        }}
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "shots")
    FUNCTION = "apply"
    CATEGORY = "TARA-H3/where swap"

    def apply(self, model, images, cross):
        T = _latent_of(len(images) - 1) + 1
        starts = _shot_starts(images, T); bounds = starts + [T]
        ranges = [(a, b - 1) for a, b in zip(bounds[:-1], bounds[1:])]
        info = ",".join(f"{a}-{b}" for a, b in ranges)
        print(f"[TARA where] shots (latent frames): {info}", flush=True)
        m = model.clone()
        if len(ranges) < 2:
            return (m, info)
        prev = m.model_options.get("model_function_wrapper")

        def wrapper(fn, args):
            fast.SHOTS.update(ranges=ranges, cross=cross)
            try:
                return _call(prev, fn, args)
            finally:
                fast.SHOTS.update(ranges=None)
        m.set_model_unet_function_wrapper(wrapper)
        return (m, info)


NODE_CLASS_MAPPINGS = {
    "TARAH3SwapPrompt": TARAH3SwapPrompt,
    "TARAH3WhereProbe": TARAH3WhereProbe,
    "TARAH3WhereMap": TARAH3WhereMap,
    "TARAH3WhereControl": TARAH3WhereControl,
    "TARAH3FitVideo": TARAH3FitVideo,
    "TARAH3ShotIsolation": TARAH3ShotIsolation,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TARAH3SwapPrompt": "TARA H3 Swap Prompt",
    "TARAH3WhereProbe": "TARA H3 Where Probe",
    "TARAH3WhereMap": "TARA H3 Where Map",
    "TARAH3WhereControl": "TARA H3 Where Control",
    "TARAH3FitVideo": "TARA H3 Fit Video (megapixels)",
    "TARAH3ShotIsolation": "TARA H3 Shot Isolation (auto cuts)",
}
