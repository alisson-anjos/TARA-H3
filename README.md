# TARA-H3

**Temporally Aligned Reference Attention for MiniMax H3**, as ComfyUI nodes.

TARA-H3 lets the generated video follow a reference video *in time* while keeping H3's native reference conditioning. The reference video stays as native H3 reference tokens. TARA-H3 then makes two changes:

1. **Shared temporal RoPE clock.** The reference video's temporal positions are shifted onto the generated video's clock, so frame *t* of the reference and frame *t* of the output share the same time coordinate.
2. **Bounded temporal attention bias.** Generated-video queries attending to reference-video keys get a soft penalty that grows with their time distance. All other attention edges stay as they are: text, pictures, reference audio, the output's self-attention and non-target queries.

It adds no learned layers. The default `reference_mode = redistribute (any LoRA)` works with the base model and any LoRA; see [TARA without a TARA LoRA](#tara-without-a-tara-lora-redistribute). With a LoRA trained with the same policy, `content (TARA LoRA)` is also available; see [Training](#training).

> **TARA is not a specific LoRA.** It is a generic mechanism for time-aligning a reference video with the generated video. Most measurements in this repository use one LoRA trained with it, *Motion Transfer TARA v1.0* (replace the performer of the reference video with the subject of a picture). Its results reflect that task and that training run (data, length, resolution, steps), not limits of TARA itself; a differently or better trained LoRA can behave differently, and a poorly trained one will look worse with or without TARA. For example, the drift on 10 s clips reflects a LoRA trained only on 4.5 s clips. The same training code can train any task where the output should follow a reference video in time (motion transfer, character or object replacement, restyling, relighting, effects, ...).

The full method, equations, numerical checks and limitations are in the technical report: [research/README.md](research/README.md).

## Examples

![Guide videos and the results with TARA: burger to coxinha, cat and dog to rabbit and tortoise, lemon soda to guarana](docs/media/motion_transfer_v2_showcase.gif)

Each pair shows the guide video and the result with TARA and the [Motion Transfer v2.0 LoRA](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI). The workflow is [`examples/motion_transfer_v2.0.json`](examples/motion_transfer_v2.0.json).

### Measured effect

With the Motion Transfer TARA v1.0 LoRA, over 15 clips with 3 seeds each and the same settings with and without the node, TARA raised motion following from 0.45 to 0.80 on close-ups and from 0.83 to 0.97 on wider shots. Details: [research/README.md §4.7](research/README.md). With a LoRA that already follows the guide well, such as Motion Transfer v2.0, the difference is often small.

## Nodes

| Node | What it does |
|---|---|
| **TARA-H3 Temporal Alignment** | Applies the clock alignment and temporal bias to the MODEL. Route its output to the sampler/guider. |
| TARA-H3 Reference Attention Binding (Experimental) | Per-Picture logit gains on top of TARA (connect after the Temporal Alignment node). |
| TARA-H3 Reference Token Drop | Optional speed-up: leaves out the motion video's predictable tokens. Works alone with any H3 model or LoRA, or connected before TARA Temporal Alignment, which then applies it together with the bias. |
| TARA-H3 Token / Word Weight Editor (Experimental) | Prompt text-key logit gains. It needs traced conditioning from [BFS Native Reference Set to Video](https://github.com/alisson-anjos/ComfyUI-BFSNodes) or the H3 CLIP plus the exact prompt. |
| **TARA H3 Swap Roles (Qwen3-VL Plato's Key)** | Extracts `(source, replacement)` roles from a 1-line swap instruction in `<1 ms` on CPU (`0 MB` VRAM) using a single-file 22 MB Qwen3-VL Plato's Key with embedded tokenizer ([`Alissonerdx/TE-PK-Minimax-H3`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/main/qwen3vl)). |
| **TARA H3 OWLv2 + V-JEPA 2 Where Map** | Builds an H3-aligned `(T, H//32, W//32)` target map using 100% native ComfyUI OWLv2 + V-JEPA 2 (layers 10–14, zero `transformers`) with shot-aware hysteresis, portrait silhouette refinement + interior hole filling, macro close-up recovery, and optional two-signal V-JEPA 2 Predictor occlusion recovery. |
| **TARA H3 Mask (SuperSAM / Molmo / SAM3) -> Where Map** | Drop-in bridge converting any ComfyUI `MASK` (e.g. from SuperSAM / SAM 3) to H3's exact `(1, 4, 4, 4, 4)` `TARA_WHERE` grid. |
| **TARA H3 Auto Timed Swap Prompt** | Turns `(source, replacement)` + `TARA_WHERE` active/macro intervals into MiniMax-H3's native structured edit prompt automatically. |
| **TARA H3 Local Reference Mass Control** | Applies exact per-token `plan.mass_log` (`0.0` outside target, auto-scaled inside target) with pure temporal scaling for `10s+` videos (`42 / T_f`), gentle `3×3` local spatial V-blur in late appearance blocks (`24..40`, post-RoPE `K` untouched) to preserve exact facial micro-expressions, on-demand **JEPA Step-0 Retry** for native `0.50–1.0 MP` HD locks, `sigma`-based multi-sampler scaling (Pika Flex 6-step, DMAD 8-step, Base 20-step), and auto Structure Guidance (`w = 1.65`) on close-up faces. |
| **TARA H3 JEPA Guider** | Drop-in `CFGGuider` replacement running analysis-only (`torch.no_grad()`, `~40 ms/step`) closed-loop supervision via CUDA `TAEH3` + `V-JEPA 2` to release stuck frames on the next step and trigger zero-overhead **Step-0 Retry** on stubborn native HD (`0.50–1.0 MP`) locks with zero pixel perturbation. |

### Universal Video Swap (Zero Manual Masks, 1-Line Prompt, Native HD & 10s+)

Full guide, architecture diagrams, side-by-side showcase videos, and model download instructions (automatic & manual): **[`docs/TARA_UNIVERSAL_SWAP.md`](docs/TARA_UNIVERSAL_SWAP.md)**.

- **Workflow (OWLv2-Large + V-JEPA 2 + JEPA Guider, fast default):** [`examples/tara_universal_swap_vjepa2.json`](examples/tara_universal_swap_vjepa2.json)
- **Workflow (SuperSAM Molmo3-4B + SAM 3.1 + JEPA Guider, pixel-accurate masks):** [`examples/tara_universal_swap_supersam.json`](examples/tara_universal_swap_supersam.json)
- **Qwen3-VL Swap Roles Plato's Key (22 MB single-file, auto-downloaded):** [`Alissonerdx/TE-PK-Minimax-H3/qwen3vl`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/main/qwen3vl)
- **TAEH3 Fast Latent Preview (auto-downloaded by `TARAH3JEPAGuider`):** [`Kijai/MiniMax-H3-TAE/vae_approx/taeh3.safetensors`](https://huggingface.co/Kijai/MiniMax-H3-TAE/blob/main/vae_approx/taeh3.safetensors) — `TARAH3JEPAGuider` natively supports **both** Kijai's 9.8 MB 2D `taeh3.safetensors` and ComfyUI's 22 MB 3D `TAEHV` format *(note: ComfyUI's built-in `TAESD` live sampler preview expects the 22 MB 3D `TAEHV` checkpoint)*.

Requirements: ComfyUI with native MiniMax H3 support; the reference video in **MiniMax H3 Reference to Video**; no Add Guide/first-frame guides on the same path; the reference video and the output at 24 fps.

**Tips**
- **The guide may be shorter than the output.** TARA aligns the part the guide covers; after it ends, the video continues with normal H3 attention.
- **Several shots and MiniMax H3 Context Windows:** every window receives the whole prompt, so a window that covers only the first shot can start playing the later ones. Turn context windows off when the video fits in memory, or describe a single scene and leave the cuts to the guide video.
- **Keep the guide and all reference pictures in the same orientation.** A sideways guide with upright pictures can give a rotated subject.

## Attention backends

The bias is the same in every backend; only the kernel changes. The default picks the fastest one and falls back automatically.

| `attention_backend` | How | Needs |
|---|---|---|
| **auto (fastest)** (default) | In `redistribute` mode, times the available kernels once on your GPU and uses the best one. In the other modes, Kitchen one-pass, then sage fused, then the partition backends | — |
| sage fused (triton) | One SageAttention Triton pass; the bias is computed inside the kernel, only on reference-key tiles of target-query rows | `sageattention` + `triton` |
| sage partitions | Exact log-sum-exp merge of SageAttention partitions | `sageattention` |
| flash partitions | Exact log-sum-exp merge of FlashAttention partitions | PyTorch CUDA |
| comfy kitchen | One-pass CUDA kernel from the comfy-kitchen fork (downloaded and SHA-256 verified on first use) | Linux sm80–sm120, Windows sm86/89/120 |
| flex (original) | PyTorch FlexAttention score modifier | PyTorch |
| flash augmented (one pass) | One FlashAttention pass with the bias carried in extra head dimensions (128 + latent frames); any number of tokens per frame | PyTorch CUDA |

**Kitchen one-pass kernel availability.** Prebuilt binaries (built per commit by CI, SHA-256 pinned in `tara_h3/h3_temporal_binaries.json`) cover Linux sm80/86/89/90/100/120 and Windows sm86/89/120. On any other NVIDIA GPU (sm80 or newer) with a CUDA toolkit installed, TARA-H3 builds the kernel once for that GPU from source files pinned by SHA-256 at the same commit (`nvcc` from `CUDA_HOME`/`CUDA_PATH` or `PATH`; on Windows also `cl`, e.g. from an "x64 Native Tools" prompt) and caches it. Set `TARA_H3_TEMPORAL_LOCAL_BUILD=0` to skip local builds, `TARA_H3_TEMPORAL_AUTO_INSTALL=0` to skip the kernel entirely, `TARA_H3_TEMPORAL_CACHE_DIR` to move the cache. Without either, auto uses sage fused (Triton compiles it on first use).

The kernel is downloaded on first use into its own cache folder and is only used by TARA; it does not change ComfyUI's default attention. A kernel that is missing or fails is skipped and logged once.

**Sparse attention.** TARA works with one **Model Sparse Attention** node (sol-attn or spark-attn), and `sparse_attention` decides what to do with it: `auto` uses it only when it is at least 20 % faster than full attention, `use connected` always uses it, `off (dense)` never does. It is optional, and with standard spark-attn the gain is small. For longer clips (`>= 24` latent frames) with `spark-attn` (`keep_percent >= 20%`), the optional advanced **`temporal_pruning`** setting (experimental, `default = off`) folds far-field `<Video 1>` frames through their summary keys using local chunked grouping (`auto (balanced 4096)` made each step about 1.45× faster in three 10 s scenes at `1472×832` or `832×1472` on an RTX 5090; the whole run gains less, and small invented details are possible; the kernel is included since v0.8.6); see [docs/ATTENTION_KERNELS.md](docs/ATTENTION_KERNELS.md#temporal-pruning-for-long-clips-spark-attn). The Motion Transfer v2.0 workflow already contains a sparse node, so you do not need to add another. If several are connected, TARA uses the last one, ignores the others and says so in the log (v0.8.2 or newer).

With `strength 0` only the clock alignment remains and the selected backend runs unchanged.

## TARA without a TARA LoRA (redistribute)

How it works, with illustrations: [docs/TARA_REDISTRIBUTE.md](docs/TARA_REDISTRIBUTE.md).

Which attention kernel is fastest, and why sparse attention helps little with TARA: [docs/ATTENTION_KERNELS.md](docs/ATTENTION_KERNELS.md).

`reference_mode = redistribute (any LoRA)` works with the base model and any LoRA that takes the video as `<Video N>`, including the TARA LoRA. The motion video keeps its native RoPE positions, so the model does not copy it the way it does under the shared clock. The temporal bias (on the aligned clock) then only **reorders** the attention that the output gives the motion video in time; the **total** share of that attention stays the native one (the motion keys' unbiased logsumexp). The output therefore looks at the right moment of the reference without leaning on it more than native H3. `reference_mass` scales that share (1 = native; lower follows the prompt more but invents more). It runs in one pass, on the Kitchen kernel or on the Sage Triton kernel, whichever is faster on your GPU. It combines with token drop (`reference_token_drop` or the Reference Token Drop node). Add Guide keyframes are kept.

Body-pose correlation with the reference (DWPose, 107 frames, clips with hard cuts):

| Setup | native H3 | redistribute |
|---|---:|---:|
| no LoRA (pika turbo), restyle to anime, 4 clips × 2 seeds | 0.22–0.93 | **0.88–0.97** (8/8 better) |
| Open Regenerate 2K IC, 2 clips | 0.29–0.63 | **0.85–0.89** |
| Viggle Remake swap, 3 clips × 2 seeds | 0.73–0.97 | **0.93–0.97** (6/6 equal or better) |
| Akatz Character Swap v1.5, 2 clips | 0.91–0.93 | **0.95–0.98** |
| Motion Transfer TARA v1.0 (TARA LoRA), 2 clips × 2 seeds | 0.07–0.87 | **0.78–0.99** (content: 0.78–0.98) |

With an editing LoRA (Remake, Akatz v1.5, TARA LoRA) the edit is kept: swapped identity about equal to native, sometimes slightly lower (Akatz v1.5 on one clip: 0.59 native vs 0.54). **Without an editing LoRA the result depends on the seed:** in a prompt-only character swap on a close-up clip, one seed kept the swap like native, another copied the reference person like `bias only` does. Copying is decided in the first steps and comes from the alignment itself (reading the matching reference frame hands over the person); lowering `reference_mass`, limiting the bias to high-noise steps, or exempting the subject's tokens from the bias (that also removes the alignment on close-ups) did not fix it. For edits without an editing LoRA, hide the person first (next section).

### Editing without an editing LoRA: anonymize the reference

`TARA-H3 Reference Anonymize` blurs the subject being replaced (a face mask from any face detector or SAM) in the frames that go into Reference to Video. Body motion, camera and cuts still give the timing; there is no face left to copy. Chain: Load Video → Reference Anonymize (mask) → Reference to Video `<Video 1>`, TARA in `redistribute`. Default blur sigma 48 px; 24 px was too weak on close-ups.

Use it **only without an editing LoRA**. With Akatz Character Swap v1.5 (one clip) the blur removed the copy but also weakened the swap (picture identity 0.52 / 0.51 in the 2nd/3rd thirds with plain redistribute vs 0.39 / 0.07 with blur): the LoRA needs to see the person it replaces. With an editing LoRA, use `redistribute` alone.

Prompt-only character swap, no LoRA, close-up clip with cuts (ArcFace identity per third of the video; *picture* = new character, *original* = reference person):

| | pose | picture (1st/2nd/3rd) | original (1st/2nd/3rd) |
|---|---:|---|---|
| native H3, seed 7 | 0.81 | 0.46 / 0.56 / 0.02 | 0.19 / 0.31 / 0.80 |
| redistribute, seed 7 | 0.97 | 0.02 / 0.02 / 0.03 | 0.60 / 0.64 / 0.77 |
| redistribute + face blur, seed 7 | 0.93–0.96 | 0.33–0.40 / 0.25–0.33 / 0.03–0.66 | 0.01–0.22 / 0.10–0.27 / 0.09–0.21 |
| native H3, seed 42 | 0.74 | 0.33 / 0.52 / 0.84 | 0.28 / 0.23 / 0.05 |
| redistribute + face blur, seed 42 | 0.98 | 0.29 / 0.34 / 0.65 | 0.22 / 0.29 / 0.12 |

On a second multi-shot clip (2 seeds) the face blur raised the swap in the first shot from 0.09 to 0.33–0.36 (native 0.20–0.25) with pose 0.94–0.95 (native 0.01–0.45). Few seeds; indicative.

Few seeds per setup; treat the numbers as indicative.

`bias only (any LoRA)` is the same without the mass preservation. It aligns as well, but the bias concentrates the attention on the matching reference frame, which makes the base model copy the video more (weaker edits without an editing LoRA). Prefer `redistribute` (the default); with a TARA-trained LoRA, `content` and `redistribute` are close.

## Reference token drop (experimental)

`reference_token_drop` (0–0.95) leaves out that share of the motion video's tokens that are most predictable from the previous frame — mostly static background — so the DiT sequence is shorter. The idea comes from [CodecOPSD](https://arxiv.org/abs/2611.31184); TARA-H3 uses its own implementation (block matching on luma, no H.264 encode, no extra training). Latent frame 0 is always kept and the kept tokens keep their original positions, so TARA's clock alignment is unchanged. Use the **TARA-H3 Reference Token Drop** node and connect the same frames that go into **MiniMax H3 Reference to Video** to its `reference_frames`. On its own it prunes the sequence for any H3 model or LoRA (native RoPE, native attention); placed before **TARA-H3 Temporal Alignment**, TARA applies the same drop together with its bias. The `reference_token_drop` input on the TARA node does the same and is kept for existing workflows.

With strength > 0 the bias runs in the sage fused kernel reading a time per token row (`flash augmented`, an exact one-pass FlashAttention fallback, is used if Triton/Sage are missing); with strength 0 the selected backend runs unchanged. Not yet combined with Reference Binding, Token Weights or sparse attention.

![w_couple: reference, native H3, TARA with 0/50/70% token drop](docs/media/token_drop/w_couple_s2.jpg)

5 clips × 3 seeds, full TARA, RTX 5090: seconds per step 3.81 → 2.95 → 2.56 (107 frames) and 12.1 → 9.1 → 7.5 (243 frames) for 0 / 50 / 70 % drop. Body-pose following is unchanged; fine face motion drops slightly (about −0.05 at 50 %, up to −0.1 at 70 %). Use 50 % as a safe setting, 70 % for wide/body shots, no drop or 50 % for talking close-ups. Comparison videos (seconds per step and total time under each panel): [cu_shots](docs/media/token_drop/cu_shots_s2.mp4) · [w_dance](docs/media/token_drop/w_dance_s2.mp4) · [w_couple](docs/media/token_drop/w_couple_s2.mp4) · [long_dance](docs/media/token_drop/long_dance_s2.mp4) · [long_wide](docs/media/token_drop/long_wide_s2.mp4); strength 0 and all tables in [`research/eval/results/token_drop_summary.md`](research/eval/results/token_drop_summary.md).

## Where the bias is applied

`bias_preset` trades exactness for speed:

| Preset | Bias on | Notes |
|---|---|---|
| **full** (default) | every block, every step | matches training |
| sigma >= 0.90 (fast) | high-noise steps only | the reference timing is laid down early; later steps run native attention |
| blocks 0-11 (fast) | first 12 transformer blocks only | fastest; some reference leakage observed |
| custom | `bias_block_start`, `bias_block_end`, `bias_sigma_min` | |

## Speed

Current numbers for the default `redistribute` mode are in [docs/ATTENTION_KERNELS.md](docs/ATTENTION_KERNELS.md). On an RTX 5090, a 10 s video at 512 × 288 takes 41 to 47 s with v0.8.1, against 71 to 73 s before.

**Older measurements** (`content` mode, before the v0.8.1 kernel):

RTX 5090, MiniMax H3 Ref2VA INT8, DMD 8 steps, 416x736, 107 frames, one reference picture plus one reference video. Seconds per sampling step, same seed:

| Attention | s/it | PSNR vs exact flash partitions |
|---|---:|---:|
| sage, no temporal bias (reference speed) | ~3.4 | — |
| flash partitions | 7.02 | reference |
| sage partitions | 5.54 | 26.5 dB |
| sage fused (triton) | 4.26 | 27.5 dB |
| **Kitchen one-pass (auto)** | **3.81** | **28.3 dB** |
| sage fused, `sigma >= 0.90` preset | 3.94 | 25.9 dB |
| sage fused, `blocks 0-11` preset | 3.58 | 17.8 dB |
| sol-attn (tau 1.3) + TARA, Kitchen one-pass | 4.93 | 25.2 dB |
| sol-attn (tau 1.3) without TARA | 3.22 | (does not follow the reference) |

Two runs of the same configuration differ by about 25–28 dB PSNR (quantized kernels are not bit-exact), so values in that range match the exact reference visually. At this short sequence (24k tokens) sol is not faster than dense; its gain grows with sequence length.

Without the TARA LoRA, the base Ref2VA model reproduces the reference video's content in this character-replacement setup, with or without TARA. TARA aligns time; the LoRA learns to use the reference video for timing while taking identity from the pictures.

## Recommendations from the measurements

- **Reference resolution matters more than output resolution.** The LoRA was trained with 672x384 reference videos (252 tokens per latent frame). At 720p with a 704x1280 reference, strength 2 lost the reference timing on some seeds; a 416x736 reference with a 720p output, or strength 0.5–1.0, tracked it without leaking the reference person's appearance. `strength_scale = auto` lowers the strength for dense references (2 → 1.07 at 704x1280); it is opt-in until evaluated on more clips.
- **Evaluation (15 clips × 3 seeds, [research/README.md §4.7](research/README.md)):** against native MiniMax H3, TARA's clock alignment raises motion following from 0.45 to 0.80 (face motion, close-ups) and from 0.83 to 0.97 (body pose, wider shots; native lags ~3 frames and fades on 10 s clips). The bias adds little on top, so `strength 0` (clock alignment only, native attention speed on any backend) is a good fast mode; keep strength 2 for the trained behavior.
- **Stay close to the training length (4.5 s).** Beyond it, outputs drift from the reference with or without the bias; use clips of about that length or windowed generation.
- `sigma >= 0.90` is a good speed preset at the training resolution, but not for dense references.

## Install

In **ComfyUI Manager**, search for `TARA-H3`. If it does not show up, clone it:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/alisson-anjos/TARA-H3
```

Restart ComfyUI. The TARA kernel for your GPU (a few MB) is downloaded and verified on first use, and replaced when an update brings a new one. `sageattention` and `triton` are optional: they add more kernels to choose from.

Example workflows are in [examples/](examples/); [`motion_transfer_v2.0.json`](examples/motion_transfer_v2.0.json) is the complete [Motion Transfer v2.0](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI) workflow with TARA. [`tara_redistribute_any_lora.json`](examples/tara_redistribute_any_lora.json) (API format: [`.api.json`](examples/tara_redistribute_any_lora.api.json)) is the minimal any-LoRA setup (Ref2VA + turbo LoRA + your LoRA + TARA in redistribute mode; drag it onto the ComfyUI canvas). They use the TARA-H3 node IDs (`TARAH3TemporalAlignment`, ...). The same nodes also ship in ComfyUI-BFSNodes under their `BFS...` IDs for now.

## Training

The default `redistribute` mode needs no special LoRA. The `content (TARA LoRA)` mode needs one trained with the same clock alignment and bias. That training implementation is in the ai-toolkit fork:

- Snapshot: [ai-toolkit @ tara-h3-v0.1.0](https://github.com/alisson-anjos/ai-toolkit/tree/tara-h3-v0.1.0)
- Policy and layout: [`toolkit/h3_native_temporal.py`](https://github.com/alisson-anjos/ai-toolkit/blob/tara-h3-v0.1.0/toolkit/h3_native_temporal.py)
- Example config: [`config/examples/train_h3_native_temporal.yaml`](https://github.com/alisson-anjos/ai-toolkit/blob/tara-h3-v0.1.0/config/examples/train_h3_native_temporal.yaml)
- Setup notes: [`docs/H3_NATIVE_TEMPORAL.md`](https://github.com/alisson-anjos/ai-toolkit/blob/tara-h3-v0.1.0/docs/H3_NATIVE_TEMPORAL.md)

Set `native_temporal_alignment: true`, keep `align_video_refs: false` and `align_image_refs: false`, and keep the native reference RoPE layout. Inference defaults (`strength 2.0`, `window 0.2 s`, `falloff 0.25 s`, `cap 6.0`) match the training defaults.

## Development

```bash
python -m pytest -q tests                  # unit tests (CPU)
python tools/compile_fused_kernel.py        # AOT-compile the fused Triton kernel for sm80-sm120, no GPU needed
python tools/verify_kitchen_manifest.py     # pinned Kitchen/Sol binaries exist with the pinned SHA-256
```

CI runs all three on every push and pull request. The optional Kitchen/Sol CUDA extension is built and released per commit by [alisson-anjos/comfy-kitchen](https://github.com/alisson-anjos/comfy-kitchen/tree/feat/h3-native-temporal); `tara_h3/h3_temporal_binaries.json` pins the release.

## License and citation

GPL-3.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The fused kernel is derived from [SageAttention](https://github.com/thu-ml/SageAttention) (Apache-2.0). To cite the method, use [research/CITATION.cff](research/CITATION.cff).
