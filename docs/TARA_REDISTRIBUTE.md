# TARA redistribute: temporal alignment for any LoRA

`reference_mode = redistribute (any LoRA)` is the default mode of `TARA-H3 Temporal Alignment` since v0.5.0. It keeps a generated video in time with a reference video (`<Video N>` in Reference to Video), with the base model or with any LoRA, with no LoRA trained for TARA.

## The problem

In MiniMax H3 Ref2VA, the reference video is extra tokens in the same attention as the video being generated. Nothing tells the model that output second 2 belongs to reference second 2: each output token spreads its attention over the whole reference. On short, continuous clips the model usually works it out. With hard cuts, fast motion or longer clips it drifts: cuts land early or late, poses lag, a shot borrows motion from another one.

## The idea in one picture

![Where one output token at time t looks](illustrations/tara_redistribute_modes.png)

The figure follows one output token at time *t* and shows how much attention it gives each part of the sequence (toy numbers; the shapes are the point):

- **native H3.** About half of the attention goes to the reference video, spread over all of its frames. The frame of the same moment (orange) gets no more than any other.
- **bias only** (the v0.4.0 mode). A penalty lowers the reference frames that are far in time. The reference now points at the right moment, but its total share collapses, so the attention to everything else (text, pictures, the output itself) grows. The model never saw that distribution in training. In practice the base model then follows the prompt less and copies the reference more.
- **redistribute.** The same penalty decides *where* inside the reference the attention goes, but the reference keeps exactly its native share. Every attention weight outside the reference (text, pictures, the output's own frames, audio) stays exactly the native one. The only change is that the share the model already gave the reference now sits on the right moment.

This is the smallest change to the attention that still aligns in time. That is why it works with LoRAs that never saw TARA: their view of the prompt, the pictures and the reference stays the one they were trained on.

## What decides "the right moment"

![Timeline and penalty](illustrations/tara_redistribute_timeline.png)

Every reference row and every output row has a physical time (H3 latent frames: one frame, then groups of four video frames). For an output query at time *t_q* and a reference key at time *t_k*, the penalty on the attention logit is

```
penalty = min(cap, strength * (max(|t_q - t_k| - window, 0) / falloff)^2)
```

The defaults are strength 2, window 0.2 s, falloff 0.25 s and cap 6:

- frames within 0.2 s get no penalty;
- the penalty then grows quickly;
- the cap keeps distant frames possible, so the model can still look across a cut when it has to.

The reference keeps its native RoPE positions; only this bias uses the aligned clock. The base model therefore reads the reference as an ordinary reference.

## The math

For one output query, split the keys into the reference video *R* and everything else *O*, with logits *s*:

```
native:        w_j = exp(s_j) / Z,      Z = sum_O exp(s) + sum_R exp(s)
redistribute:  w_j = exp(s_j)                    / Z      for j in O       (unchanged)
               w_j = M_R * exp(s_j - p_j) / sum_R exp(s - p) for j in R
               where M_R = sum_R exp(s) / Z is the native share of the reference
```

Inside the reference the weights are the biased softmax; their sum is the native share *M_R*. In logit form, each reference logit gets `-p_j + log(sum_R exp(s)) - log(sum_R exp(s - p))`: the penalty plus one per-query constant that restores the share. `reference_mass` multiplies *M_R*; 1 keeps the native share.

## How it runs

The default `attention_backend = auto` runs it in one pass, on the Kitchen CUDA kernel or on the Sage Triton kernel, whichever is faster on your GPU (see [ATTENTION_KERNELS.md](ATTENTION_KERNELS.md)). The Sage INT8 Triton kernel walks over the keys once and keeps three running sums per query:

- everything outside the reference;
- the reference with the penalty (weights and values);
- the reference without the penalty (normalizer only).

It merges them at the end with the formula above. It matches an exact float64 dense reference in the tests (INT8 noise only, same as the other Sage backends). Before v0.8.1, a full 107-frame 416x736 render took about 39 s on an RTX 5090, against about 34 s for `bias only` on the Kitchen one-pass kernel and 45-48 s on the partition backends. With token drop (`reference_token_drop` or the Reference Token Drop node) the same kernel reads a time per kept row; at 50 % drop a render takes about 30 s, with body-pose correlation 0.95-0.97 against 0.97 without drop.

## Results

![Measured timing](illustrations/tara_redistribute_results.png)

Body-pose correlation with the reference (DWPose, 107 frames, clips with hard cuts). Higher means the output moves at the same time as the reference. Across all tested setups, redistribute is in time where native H3 drifts:

- with no LoRA;
- with editing LoRAs that use the reference as `<Video 1>`;
- with the TARA LoRA, where it is close to `content`.

Few clips and seeds per setup, so treat the ranges as indicative.

Editing is kept:

- **Restyle with no LoRA:** a CLIP "anime vs photo" score equal to or higher than native in 7 of 8 cases.
- **Swap LoRAs:** they keep the swapped identity in most cases. One seed of one clip copied the reference person in the first shot.

## Limits

- **Prompt-only person swap with no editing LoRA.** Reading the right reference frame also hands the model the person of that frame. Without a LoRA that says "replace them", some seeds copy that person. If you edit people with no LoRA, blur the face in the reference with `TARA-H3 Reference Anonymize`: timing still comes from body, camera and cuts. Do not use it with an editing LoRA; the LoRA needs to see whom it replaces.
- **Guide latents.** LoRAs that take the video through Add Guide (guide latents) instead of `<Video N>` are outside TARA's scope.

## Which mode

| You use | reference_mode |
|---|---|
| the base model or any LoRA with `<Video N>` | `redistribute (any LoRA)` (default) |
| a LoRA trained with TARA | `content (TARA LoRA)` or `redistribute`; they are close |
| maximum speed (Kitchen one-pass) | `bias only (any LoRA)` (copies more without an editing LoRA) |

Leave the other controls at their defaults to start; see [TARA_PARAMETERS.md](TARA_PARAMETERS.md):

- `strength` 2, `window_seconds` 0.2, `falloff_seconds` 0.25, `max_penalty` 6;
- `reference_mass` 1;
- `bias_preset` full (limiting the bias to some blocks or steps lost the alignment in tests).

The illustrations are rendered by [illustrations/render_tara_redistribute.py](illustrations/render_tara_redistribute.py).
