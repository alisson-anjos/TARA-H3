# TARA-H3 Universal Video Swap (Plato's Key + OWLv2/V-JEPA 2 + Local Mass Control)

Training-free, zero-manual-mask, single-line-prompt **universal video object & character swap** for **MiniMax-H3 Ref2VA** (`pika_h3_flex_ref2va`) + **TARA-H3** in ComfyUI.

Provide a source video (`<Video 1>`), a reference image (`<Picture 1>`), and a **one-line instruction** (e.g. `"Transform phone into book."`, `"Replace the woman with the pink hair woman"`, `"Replace green can with orange energy drink can."`). No hand-drawn masks, no LoRA retraining, and no long manual prompts required.

---

## Visual Showcases (Click Any Thumbnail to Play MP4)

| Scenario | Side-by-Side Showcase (`<Video 1>` \| `<Picture 1>` \| `TARA-H3 Output`) |
|---|---|
| **Multi-Scene Product Commercial + Water Splashes**<br/>`"Replace green can with orange energy drink can."`<br/>*(Zero-SAM Silhouette + `mask_ref_bg = True` + JEPA Guider)* | [![Energy Can Swap](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/showcase/universal_swap/showcase_energy_can_sidebyside_thumb.jpg)](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/showcase/universal_swap/showcase_energy_can_sidebyside.mp4) |
| **Close-Up Portrait + Facial Micro-Expressions**<br/>`"Replace the woman with the pink hair woman."`<br/>*(V-JEPA 2 Silhouette preserves beige wall + Auto SG 1.65 locks lip-bite & eyebrows)* | [![Close-Up Face Swap](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/showcase/universal_swap/showcase_face_closeup_sidebyside_thumb.jpg)](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/showcase/universal_swap/showcase_face_closeup_sidebyside.mp4) |
| **Small Object + Empty Countdown Cutaway**<br/>`"Transform phone into book."`<br/>*(Hands/fingers & countdown cutaway preserved untouched)* | [![Phone to Book Swap](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/showcase/universal_swap/showcase_phone_book_sidebyside_thumb.jpg)](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/showcase/universal_swap/showcase_phone_book_sidebyside.mp4) |
| **Selective Multi-Person Swap (1 of 2 Dancers)**<br/>`"Replace the woman in orange shirt with the pink hair woman."`<br/>*(Only front dancer swapped; second dancer behind stays 100% untouched)* | [![Two Dancers Selective Swap](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/showcase/universal_swap/showcase_two_dancers_sidebyside_thumb.jpg)](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/showcase/universal_swap/showcase_two_dancers_sidebyside.mp4) |

---

## Architecture Overview

```mermaid
flowchart LR
    A["1-Line Instruction<br/>e.g. 'Replace green can with orange can.'"] --> B["LFH3SwapRoles<br/>Qwen3-VL Plato's Key<br/>(&lt;1 ms CPU)"]
    B -->|source| C1["Option A (Fast):<br/>LFH3VJepa2WhereMap<br/>OWLv2 + V-JEPA 2 L10-14<br/>+ Zero-SAM Silhouette"]
    B -->|source| C2["Option B (Pixel-Perfect):<br/>SuperSAM / SAM 3<br/>-> LFH3MaskToWhereMap"]
    V["Source Video<br/>(TARAH3FitVideo)"] --> C1
    V --> C2
    C1 -->|TARA_WHERE| D["LFH3AutoTimedPrompt<br/>Timed H3 Edit Prompt"]
    C2 -->|TARA_WHERE| D
    C1 -->|TARA_WHERE| E["LFH3LocalMassControl<br/>Per-Token mass_log +<br/>Optional RefBG Suppression"]
    C2 -->|TARA_WHERE| E
    B -->|source| E
    D --> F["MiniMaxH3ReferenceToVideo"]
    E --> G["TARAH3JEPAGuider<br/>(TAEH3 + V-JEPA 2 Analysis-Only<br/>~40 ms/step Closed-Loop)"]
    F --> G
    G -->|per-frame mass feedback| E
    G --> H["SamplerCustomAdvanced<br/>(6 steps, CFG 1, lcm)"]
```

---

## 1. Qwen3-VL Swap Roles Plato's Key (`LFH3SwapRoles`)

### What it is and why it exists
Instead of asking users to write multi-paragraph structured prompts or running a heavy LLM just to parse `"Replace the woman with the pink hair woman"`, `LFH3SwapRoles` uses a **single-file 22.6 MB closed-form Ridge Plato's Key** calibrated directly from **`Qwen3-VL-32B`**'s vocabulary embeddings (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`), with the exact Qwen3-VL `tokenizer.json` embedded inside as a zlib-compressed `uint8` tensor (`tokenizer_json_zlib`, SHA-256 verified):

- **HuggingFace repo:** [`Alissonerdx/TE-PK-Minimax-H3`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/main/qwen3vl)
- **Single self-contained file:**
  - `qwen3vl/h3_swap_roles_qwen3vl_pk.safetensors` (`22.6 MB`: `vocab [151936, 64] fp16`, `projection [576, 512] fp32`, `readout [1089, 3] fp32`, + embedded `tokenizer_json_zlib [uint8]` `1.92 MB`, SHA-256 verified)
- **Calibration metrics (v3):** `fit = 150,000` (`50k Senorita-2M` + `50k CoinVE-200K` + `25k` shared-head EN compounds + `25k` PT compounds, `ridge = 0.001`), **86.7% Senorita-2M**, **72.0% CoinVE-200K long compounds** (up from 1.5% in v1), **71.3% PT compounds**, **`< 1 ms` on CPU**. Supports varied natural verbs (`replace`, `swap`, `switch`, `substitute`, `transform`, `turn`, `change`, `modify`, `edit`, `make ... look like`, `morph`, `troque`, `substitua`, `mude`, `transforme`).

#### Why Build a Plato's Key for Qwen3-VL Itself? (Self-Key Design)
Most Plato's Keys translate *between* two different models (e.g., Gemma 4 → Qwen3-VL-32B). Here, we built a **self-readout Plato's Key directly on MiniMax-H3's own native text encoder (`Qwen3-VL-32B`)** for three specific engineering reasons:
1. **Zero LLM inference & zero VRAM (`< 1 ms` CPU, 22.6 MB single file):** Running a 32B VLM autoregressively—or loading a second helper LLM—just to parse `"Replace the woman with the pink hair woman"` into `(source, replacement)` wastes seconds and gigabytes of VRAM. Projecting Qwen3-VL's own pretrained token-embedding table (`151,936 × 64` fp16) through a local context window + closed-form Ridge readout (`1089 × 3`) reads the swap roles in `< 1 ms` on CPU without ever loading the 32B weights for parsing.
2. **Deterministic, zero hallucination, stronger than regex:** Unlike brittle regex rules, the Ridge readout generalizes across natural English and Portuguese phrasing (`"Transform X into Y"`, `"Replace the X with Y"`, `"Swap X for Y"`, `"Troque X por Y"`), and unlike an autoregressive LLM it never hallucinates broken JSON or extra text—ambiguous inputs fail cleanly so you can switch to `mode = manual`.
3. **Exact tokenizer & geometry alignment with H3:** Because Qwen3-VL's exact `tokenizer.json` is embedded directly inside the `.safetensors` (SHA-256 verified) alongside its token-embedding subspace, role extraction stays natively aligned with H3's text encoder with zero extra files to manage.

- **Modes:**
  - `contextual` *(default)*: extracts `(source, replacement)` automatically from your 1-line instruction.
  - `manual`: enter `source` and `replacement` directly (useful for multi-word disambiguation like `"man in brown jacket"` or `"snack bag"`).
  - `original`: passes the instruction through untouched.

### Automatic Download (Default) & Manual Placement
- **Automatic:** On first execution, `LFH3SwapRoles` automatically downloads the single `.safetensors` file from [`Alissonerdx/TE-PK-Minimax-H3`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/main/qwen3vl) into ComfyUI's standard Plato's Key directory (`ComfyUI/models/clip_projections/`, matching [`ComfyUI-H3-Text-Encoders`](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders)):
  ```text
  ComfyUI/models/clip_projections/
  └── h3_swap_roles_qwen3vl_pk.safetensors
  ```
- **Manual (offline / pre-install):** Download `h3_swap_roles_qwen3vl_pk.safetensors` from the link above and place it in `ComfyUI/models/clip_projections/`. No separate tokenizer file is needed. Once present locally, the node never makes a network request.

---

## 2. Spatio-Temporal Tracking (`TARA_WHERE`)

MiniMax-H3's video VAE packs every 17 pixel frames into 5 latent frames with exact temporal spans `(1, 4, 4, 4, 4)` and spatial stride `32×32`. Both tracking options output an H3-aligned binary map `TARA_WHERE` of shape `(T, H//32, W//32)`:

### Option A — Native ComfyUI OWLv2 + V-JEPA 2 (`LFH3VJepa2WhereMap`, Fast Default, Zero `transformers`)
- **100% Native ComfyUI Implementation (`tara_h3/h3_native_vision.py`):** Uses ComfyUI's own `folder_paths`, `comfy.utils.load_torch_file`, `comfy.ops.disable_weight_init`, `comfy.ldm.modules.attention.optimized_attention`, and `comfy.model_management` — **zero `transformers` dependency** (works regardless of installed `transformers` version!) and loads only the first 14 encoder blocks of V-JEPA 2 (`cosine = 1.000000` bit-for-bit parity vs reference).
- **Models (auto-downloaded on first run into `ComfyUI/models/`):**
  - **OWLv2** (`owl_model` dropdown) → `ComfyUI/models/detection/owlv2/<model_name>/`:
    - `google/owlv2-large-patch14-ensemble` *(default — ~1.75 GB, strongest on people/back-views)*
    - `google/owlv2-base-patch16-ensemble` *(~600 MB, 2.5× faster for simple objects)*
  - **V-JEPA 2 ViT-L** → `ComfyUI/models/vjepa2/vjepa2-vitl-fpc64-256/`:
    - `facebook/vjepa2-vitl-fpc64-256` *(~1.2 GB, intermediate layers `10, 12, 14` spatially centered per tubelet)*
- **Manual placement (offline / pre-install):**
  ```text
  ComfyUI/models/
  ├── clip_projections/
  │   └── h3_swap_roles_qwen3vl_pk.safetensors
  ├── vae_approx/
  │   └── taeh3.safetensors
  ├── vjepa2/vjepa2-vitl-fpc64-256/
  │   ├── config.json
  │   └── model.safetensors
  └── detection/owlv2/owlv2-large-patch14-ensemble/
      ├── config.json
      ├── model.safetensors
      ├── vocab.json
      └── merges.txt
  ```
- **Key mechanisms built into `h3_vjepa2_where.py`:**
  1. **Exact H3 VAE `(1, 4, 4, 4, 4)` mapping + cut-boundary union** (zero temporal drift across long clips).
  2. **Shot-aware hysteresis & intra-shot bridging:** within a continuous shot confirmed by OWLv2, keeps tracking even when a person turns their back, while keeping unrelated cutaway shots (e.g., countdown intertitles) strictly `0.0`.
  3. **V-JEPA 2 large-box silhouette refinement:** when OWLv2's bounding box covers `>= 50%` of the frame (e.g., close-up portraits), separates foreground from uniform background corners so the original wall/background stays `where = 0` (`mass = 1.0`, bit-for-bit untouched).
  4. **RGB-histogram macro close-up recovery:** detects full-frame macro shots of a product label (`rgb_hist_sim >= 0.60` vs `< 0.30` on unrelated cutaways) without any extra model.
- **Manual pre-download (optional):**
  ```bash
  huggingface-cli download google/owlv2-large-patch14-ensemble
  huggingface-cli download facebook/vjepa2-vitl-fpc64-256
  ```
  *(Stored automatically in `~/.cache/huggingface/hub/`.)*

### Option B — SuperSAM (`Molmo3-4B + SAM 3.1`) / SAM 3 (`LFH3MaskToWhereMap`)
- If you have [`SuperSAM`](https://huggingface.co/Alissonerdx/SuperSAM) (or any SAM 3 / Molmo node outputting a ComfyUI `MASK`) installed, plug its `MASK` output + `TARAH3FitVideo` `images` into **`LFH3MaskToWhereMap`**.
- Converts pixel-accurate `(N, H, W)` masks directly to H3's exact `(1, 4, 4, 4, 4)` `TARA_WHERE` grid.
- **Speed tip:** In `H3SuperSAMSegment`, set `molmo_every_n_frames = 15` to `30` with `temporal_tracking = True` so Molmo3-4B runs only on keyframes while SAM 3.1 tracks the rest of the clip.

---

## 3. Auto Timed Prompt & Per-Token Local Mass Control

### `LFH3AutoTimedPrompt`
Converts `(source, replacement)` + active/inactive/macro spans from `TARA_WHERE` into MiniMax-H3's native structured edit format (`object_swap:` / `character_swap:` with exact `[start - end]` timestamps, `"Never copy the background or setting of <Picture 1>."`, and automatic `"Extreme macro close-up"` phrasing when a shot fills `>= 75%` of the frame).

### `LFH3LocalMassControl` (Per-Token `plan.mass_log` + `<Picture 1>` Background Suppression + Auto Structure Guidance)
Instead of blurring K/V, suppressing `<Picture 1>` globally, or blending latents (which cause double-exposure ghosts and color drift), `LFH3LocalMassControl` applies a **1D per-token `plan.mass_log`** inside `minimax_h3_temporal_fast.py`:

- **Outside `where == 0`:** `mass_log = 0.0` — **bit-for-bit identical** to native MiniMax-H3 + TARA-H3 (background, lighting, hands, splashes, text, and cutaway shots stay completely untouched).
- **Optional `<Picture 1>` Background Token Suppression (`mask_ref_bg = False`, default):** When enabled (`True`), detects border-connected studio backdrop tokens inside `<Picture 1>`'s own latent via flood-fill and excludes them directly from DiT attention (`ref_key_masks`). Great for isolated products/cans on a solid studio backdrop (eliminates rectangular backdrop paste on frame 0); keep `False` for portraits wearing white/light clothes on a white background so clothes are never clipped.
- **Inside `where == 1` (`auto_scale = True`, default):**
  - **Small/medium objects (`cov < 45%`) & macro product commercials:** `eff_mass = 0.02` across `steps = 0-5` so high-contrast printed labels/logos never reappear on late steps.
  - **Large hero subjects & close-up faces (`is_person` or `cov >= 45%`, non-macro):** smoothly ramps `eff_mass` to `0.55–0.65` on `steps = 0-1` and automatically enables **TARA Structure Guidance (`w = 1.65` at `sigma >= 0.30`)** for people/faces only — locking eyebrows, eye gaze, mouth micro-expressions, hands, and original scene background without color halos on high-contrast products.
- **Beyond swaps:** Because `LFH3LocalMassControl` accepts any `TARA_WHERE` (from OWLv2+V-JEPA 2 or any ComfyUI `MASK`), it also works for **virtual try-on / clothes**, **background replacement** (`InvertMask` → `LFH3MaskToWhereMap`), **video object removal / inpainting**, and **localized VFX / re-texturing**.
- **Manual override:** Set `auto_scale = False` to control `inside_mass`, `steps`, `structure_guidance`, `sg_sigma_min`, and `pic_boost` directly.

### `TARAH3JEPAGuider` (Real-Time Analysis-Only JEPA Guider via TAEH3 + V-JEPA 2)
Drop-in replacement for `CFGGuider` on `SamplerCustomAdvanced`:
- **How it works (Analysis-Only Closed-Loop, `~40 ms/step`, `no_grad`):** After each denoising step, unpacks the predicted video latent `x0_pred`, decodes 16 evenly spaced frames on CUDA via **`TAEH3`** (`~3 ms`), and runs **V-JEPA 2 (layers 10–14)** (`~35 ms`, `no_grad`) purely to **analyze** the emerging video — **never injecting approximate autoencoder gradients into `x0_pred`** (zero color shift, zero skin desaturation, zero noise). If any active frame inside `TARA_WHERE` still clings closely to the original object (`jepa_in_t > stick_threshold`), it signals `LFH3LocalMassControl` to lower that frame's `mass_log` to `erase_mass` (`0.02`) on the next step.
- **TAEH3 Model (auto-downloaded or manual):** [`Kijai/MiniMax-H3-TAE/blob/main/vae_approx/taeh3.safetensors`](https://huggingface.co/Kijai/MiniMax-H3-TAE/blob/main/vae_approx/taeh3.safetensors) → `ComfyUI/models/vae_approx/taeh3.safetensors`. `TARAH3JEPAGuider` natively supports **both** Kijai's 9.8 MB 2D `taeh3.safetensors` (`1.weight .. 23.weight`) and ComfyUI's 22 MB 3D `TAEHV` (`decoder.*`). *(For ComfyUI's built-in live `TAESD` sampler previews, set Preview Method to `TAESD` and use the 22 MB 3D `TAEHV` checkpoint.)*

---

## 4. Ready-to-Use Workflows

Both workflows are included in `examples/`:

1. **`examples/tara_universal_swap_vjepa2.json`** — Fast universal swap using **Qwen3-VL Plato's Key + OWLv2-Large + V-JEPA 2 + `LFH3LocalMassControl`**.
2. **`examples/tara_universal_swap_supersam.json`** — Pixel-accurate swap using **Qwen3-VL Plato's Key + SuperSAM (`Molmo3-4B + SAM 3.1`) → `LFH3MaskToWhereMap` + `LFH3LocalMassControl`**.

### Required Python Packages
```bash
pip install tokenizers safetensors huggingface_hub pillow numpy
```
*(No `transformers` required — V-JEPA 2, OWLv2, and the Qwen3-VL Plato's Key all run natively on PyTorch + ComfyUI ops!)*

### Quick Troubleshooting
| Symptom | Fix |
|---|---|
| First frames leak `<Picture 1>` background on a single-shot video | Set `TARAH3ShotIsolation` `cross = 1.0` (prevents false shot splits on single-shot clips). |
| Compound source noun got trimmed (e.g. `"snack bag"` → `"bag"`) | Switch `LFH3SwapRoles` `mode` to `manual` and type the full compound phrase in `source`. |
| Want stronger/weaker replacement or custom expression lock | Set `auto_scale = False` on `LFH3LocalMassControl` and tune `inside_mass`, `steps`, and `structure_guidance`. |

---

## 5. How Per-Token `mass_log` + Auto Structure Guidance Works Inside the DiT

```mermaid
flowchart TD
    Q["Target Query Token q(t, y, x)<br/>in DiT Attention Block (0..49)"] --> CHK{"where(t, y, x) == 1?"}
    CHK -->|No: Background / Hands / Cutaway| BG["mass_log = 0.0<br/>Bit-for-bit native H3 + TARA"]
    CHK -->|Yes: Target Object / Subject| FG{"auto_scale Regime"}
    FG -->|"Small/Medium Object (cov &lt; 45%)<br/>or Macro Commercial"| OBJ["mass_log = log(0.02)<br/>steps 0-5 (all 6 steps)<br/>Erases high-contrast logos/labels"]
    FG -->|"Large Hero / Person / Face<br/>(is_person or cov &gt;= 45%)"| HERO["mass_log = log(0.55..0.65)<br/>steps 0-1 + Auto Structure Guidance<br/>w = 1.65 (sigma &gt;= 0.30)<br/>Locks eyebrows, mouth, hands &amp; scene"]
    BG --> MERGE["Exact LSE Merge:<br/>merge(rest, video1_acc, native_lse + mass_log)"]
    OBJ --> MERGE
    HERO --> MERGE
```

Inside `tara_h3/minimax_h3_temporal_fast.py`:
```python
ml = getattr(plan, "mass_log", 0.0)
if torch.is_tensor(ml):
    ml = ml[start - ta : stop - ta][None, None, :]
acc, _ = merge(rest[0], rest[1], acc, native_lse + ml)
```
Because `mass_log` operates solely on the exact log-sum-exp normalizer of `<Video 1>` during TARA's `redistribute` merge:
- **No K/V blurring or projection corruption.**
- **No negative `<Picture 1>` bias outside the object** (zero color shift on shirts/sunglasses/sky).
- **No denoised-space latent blending** (zero double-exposure transparency).

### Internal Flow of `TARAH3JEPAGuider` (Analysis-Only Closed-Loop)

```mermaid
flowchart TD
    S["Step n: SamplerCustomAdvanced calls<br/>TARAH3JEPAGuider.predict_noise(x, sigma)"] --> P["1. Clean Native DiT Step<br/>denoised = super().predict_noise(...)<br/>(x0_pred is NEVER perturbed!)"]
    P --> U["2. Unpack FLOW_AV Latent<br/>vid = unpack_latents(denoised, latent_shapes)[0]<br/>(audio latent stays untouched)"]
    U --> T["3. Fast CUDA Analysis Decode (no_grad)<br/>TAEH3 decodes 16 evenly spaced latents (~3 ms)"]
    T --> J["4. V-JEPA 2 L10-14 Features (no_grad)<br/>Spatially centered h_pred [8, 16, 16, 1024] (~35 ms)"]
    J --> M["5. Per-Tubelet Comparison vs &lt;Video 1&gt;<br/>jepa_in_t = cos(h_pred, h_ref) inside TARA_WHERE<br/>stuck_t = (jepa_in_t &gt; stick_threshold)"]
    M -->|"stuck_t has frames"| FB["6a. Update JEPA_CLOSED_LOOP_STATE<br/>dl_per_token[stuck_t] = log(erase_mass)<br/>LFH3LocalMassControl applies it on step n+1"]
    M -->|"No stuck frames"| OK["6b. Keep Base Schedule<br/>(zero overhead, native smoothness)"]
    FB --> RET["Return unmodified denoised (x0_pred)<br/>to SamplerCustomAdvanced"]
    OK --> RET
```

**Why Analysis-Only (`no_grad`) instead of backpropagating through TAEH3 into `x0_pred`?**
1. **Zero adversarial color shift:** Backpropagating a frozen ViT loss directly into `x0_pred` (even through an exact VAE, and especially through a tiny autoencoder like `TAEH3`) finds high-frequency/color shortcuts that desaturate human skin and oversaturate hair. Keeping `TAEH3 + V-JEPA 2` strictly in `torch.no_grad()` and steering only the clean DiT attention normalizer (`mass_log`) guarantees 100% pure native image quality.
2. **2× faster & half the VRAM (`~40 ms/step`):** No autograd graph is stored across TAEH3 or V-JEPA 2 blocks.
3. **Zero temporal flicker:** Because `x0_pred` is never partially edited on a subset of frames, all 42+ latent frames remain temporally coherent.

### Resolution, Duration & Multi-Sampler Scaling (`0.25 MP` → `1.0 MP`, `10s+`, `DMAD 8-step`, `Base 20-step`)

In single-stream DiTs like MiniMax-H3 Ref2VA, scaling up resolution (`0.25 MP` → `0.50 MP` / `1.0 MP`) or duration (`6s` → `10–15s`) increases `<Video 1>` tokens from `10,584` up to `35,000+` while `<Picture 1>` stays constant, causing softmax dilution and sharper `Q·K_video` identity spikes. `LFH3LocalMassControl` handles this automatically when `auto_scale = True`:

| Scaling Dimension | Automatic Adaptation in `LFH3LocalMassControl` | Validated Result |
|---|---|---|
| **Long Videos (`10–15s`, `> 44` latent frames)** | Pure temporal duration scaling (`token_scale = 42 / T_f`) keeps the `<Video 1>` vs `<Picture 1>` attention ratio invariant without over-crushing short HD close-ups | `10s` (`243` frames @ `0.25 MP`) swaps end-to-end across all shots with exact facial expressions & zero flicker |
| **Close-Up Micro-Expressions (`0.25 MP` & `0.50 MP` HD)** | Gentle **masked `3×3` local spatial V-blur** (`v_keep = 0.70`) in late appearance blocks (`24..40`), keeping early/mid geometry blocks (`0..23`) and post-RoPE `K` 100% intact + Auto SG `1.65` | Preserves exact mouth closure, lip-biting, and raised eyebrows at both `0.25 MP` and `0.50 MP` HD with zero invented talking |
| **Stubborn Native HD (`0.50 MP` – `1.0 MP`) via JEPA Step-0 Retry** | **Zero-overhead on normal videos**: if `TARAH3JEPAGuider` detects at Step 0 that a high-res (`h×w > 320`) clip clung to `<Video 1>` with healthy motion (`jepa_in > jepa_out + 0.08` or any stuck tubelet `n_stuck >= 1`), it re-evaluates Step 0 **once** with appearance-block softening (`blocks 16..38` @ `0.50 MP`, `blocks 12..40` + `pic_boost` @ `1.0 MP`, `blocks 6..42` + `pic_boost` for HD objects/macro shots) | Native `544×928` (`0.50 MP`) and `736×1312` (`1.0 MP`) swap cleanly with zero upscaling and zero manual tuning |
| **Multi-Step Schedulers (`DMAD 8-step euler+beta`, `Base 20-step euler+simple`)** | Detects gentle schedules (`step 1 sigma >= 0.985` vs Pika Flex `lcm` at `0.973`) and switches `auto_scale` from step-index gating (`0-1`) to **`sigma`-based gating (`sigma >= 0.88`, `eff_mass <= 0.10`)** | Works on **Pika Flex (6-step `lcm`)**, **DMAD (8-step `euler+beta`)**, and **Base H3 without any LoRA (20-step `euler+simple`, `cfg=2.0`)** |
| **Extreme Action / Backflips (`is_mixed_action_hero` + Hole Filling)** | `_fill_mask_holes` closes any interior silhouette gaps (e.g. eye/face tokens); for mixed close-up + wide/action clips (`max_cov >= 50%` & `min_cov <= 25%`), drops `eff_mass` to `0.04` across wide/mid-air frames (`cov <= 40%`), extends suppression to `steps 0-4`, and strengthens local `3×3` V-blur (`0.45`) | Keeps swapped character identity across close-up, mid-air backflip, sword swings, and landing |
| **Optional V-JEPA 2 Predictor (`use_predictor_occlusion = True`)** | Runs the 12-layer `NativeVJEPA2Predictor` (already inside `vjepa2-vitl-fpc64-256/model.safetensors`, zero extra download) combining predicted features (`pred_sim`) + observed features (`obs_sim`) + local z-score saliency (`>= 1.6`) to recover empty occluded tubelets | Recovers occluded/blurred frames (`42/42` active latent frames) without leaking into unrelated cutaways |

---

## 6. Research Log: Everything We Experimented & Why Alternatives Were Rejected

This section documents every mechanism tested during development so future contributors know what worked, what failed, and why.

### A. Tracking & Alignment Findings
1. **V-JEPA 2 Layer Sweep (`L24` vs `L10–14` Spatially Centered):**
   - Final layer (`L24`) gave poor object-vs-cutaway separation (`gap = +0.068`).
   - Intermediate layers `(10, 12, 14)` spatially centered per tubelet (`h - h.mean(dim=(1,2))`) raised separation to **`gap = +0.223`** (`0.748` on phone frames vs `0.380` on countdown cutaways).
2. **H3 VAE Temporal Stride Drift:**
   - Approximating latent-to-pixel frames with `4*t - 3` drifted by up to **18 frames (0.75 s)** on 141-frame videos.
   - Exact H3 VAE `(1, 4, 4, 4, 4)` mapping per 17-frame group (`latent_of`, `latent_to_pixel_frame`, `latent_frame_span`) plus cut-boundary union eliminated all drift.
3. **Why Spatially Centered V-JEPA 2 Missed Macro Close-Ups (`1.mp4`, `f=0..60`):**
   - When a product fills 100% of the screen, subtracting the frame mean (`h - h.mean`) subtracts the object itself (`sim = 0.21–0.39`, indistinguishable from empty cutaways `0.24–0.31`).
   - Comparing an 8×8×8 RGB histogram of the OWLv2-detected object pixels against undetected frames separated macro object frames (**`0.70–0.98`**) cleanly from unrelated cutaways (**`0.25–0.26`**) in `< 2 ms` on CPU with zero extra models.
4. **Why OWLv2 Rectangular Boxes Leaked Background in Close-Up Portraits:**
   - On close-up faces (`3237030977460759_1.mp4`), OWLv2's bounding box + `margin=1` covered `100.0%` of tokens (including the beige wall corners), letting `<Picture 1>`'s white backdrop leak into the wall.
   - Refining large boxes (`box_cov >= 0.50`) via V-JEPA 2 foreground-vs-corner-background similarity reduced coverage from `100.0%` to **`47.9%`**, keeping the original beige wall bit-for-bit intact.
5. **OWLv2 Base vs Large Benchmark (42 latent frames):**
   - `2181499815803932.mp4` (`woman`, turning around): Base `13/42` (`6.8 s`) vs **Large `42/42`** (`18.1 s`).
   - `shots_20.mp4` (`phone`): Base `28/42` (`2.6 s`) vs Large `28/42` (`7.1 s`).
   - Both are exposed via the `owl_model` dropdown on `LFH3VJepa2WhereMap`.

### B. Abandoned DiT Control Mechanisms (Do Not Repeat)
| Approach Tested | Observed Failure Mode |
|---|---|
| 1-step H3 diffusion probe (`TARAH3WhereProbe`) on small objects | Picked person/face blocks `[17, 14, 19]`, expanded to `43–100%`, froze scene after frame 48. |
| `_hold_scene` (`scene = 3.0` in `minimax_h3_where_swap.py`) | Merged `flash_with_lse` without TARA temporal bias, corrupting attention and erasing the subject. |
| Negative `reference_biases` (`pic_suppress = 8.0` outside mask) | Corrupted global color/outfit (blue shirt turned white, sunglasses vanished, countdown timing drifted). |
| `LFH3VJepa2LatentAnchor` + `LFH3VJepa2EraseRef` + `frame_level=True` | Double-exposure transparency (basket visible through book), ghost pedestrians, blurred faces/arms. |
| Per-head visual routing (`A, B, C`) | `0/31` book detections on `shots_20.mp4`. |
| `inside_mass = 0.15` only on `steps = 0-3` for high-contrast product ads | Steps `4-5` restored `mass = 1.0` and reconstructed the original `OSHEE` / `POPCORN CHICKEN` logos. Solved by `0.02` across `steps = 0-5` inside tight boxes. |
| `inside_mass = 0.02` across `steps = 0-5` on large subjects (`>= 45%`, e.g., doll → police cat) | Starved `<Video 1>` globally and let `<Picture 1>`'s garage background replace the bedroom. Solved by the large-hero regime (`0.55–0.65`, `steps = 0-1`, `SG = 1.65`). |
| `TARAH3ShotIsolation` (`cross = 0.3`) false-splitting a single-shot clip (`0-7, 8-41`) | Isolated `f=0..25` around the I-frame `t=0`, causing `<Picture 1>`'s background to leak into the opening frames. Solved with `cross = 1.0` + `"Never copy the background or setting of <Picture 1>."`. |

### C. Native ComfyUI Loader Parity (`tara_h3/h3_native_vision.py`, Zero `transformers`)
| Model | Reference (`transformers`) vs Native ComfyUI (`h3_native_vision.py`) |
|---|---|
| **V-JEPA 2 ViT-L** (Layers 10, 12, 14; 14L partial load) | `cosine = 1.000000`, `max_abs_diff = 0.00000` on all 3 layers |
| **OWLv2 Base (`patch16`)** | Score diff `< 0.03`, box IoU `> 0.98` |
| **OWLv2 Large (`patch14`)** | Score diff `< 0.02`, box IoU `> 0.99` |
| **E2E (`sys.modules["transformers"] = None`)** | `LFH3SwapRoles` + `OWLv2` + `V-JEPA 2` + `fuse_owlv2_vjepa2_where_map` passed cleanly |

### D. Validated End-to-End Scenarios (100% Automatic Defaults)
1. **Small object + empty cutaway** (`shots_20.mp4`, `"Transform phone into book."`, 141f) — clean book, countdown cutaway preserved.
2. **Medium object** (`lfpilot_computer_book.mp4`, `"Transform computer into book."`, 39f) — clean book, scene-neutral.
3. **7-scene multi-instance product commercial** (1–3 `OSHEE` bottles → orange `Monster` cans across splashes/fruit/music notes) — all 7 scenes swapped.
4. **Macro-intro + open-shot product commercial** (`1.mp4`, `"Replace package with book."`, 0.0s–5.88s) — macro book pages/cover + tight-box open shots preserving exact hands and motion.
5. **Full-body person turning around** (`2181499815803932.mp4`, kitchen) — `42/42` continuous latent frames, zero revert when turning away.
6. **Close-up portrait with facial micro-expressions** (`3237030977460759_1.mp4`) — beige wall preserved via V-JEPA 2 silhouette + clean outfit + eyebrows & mouth locked via auto `structure_guidance = 1.65`.
7. **Non-human character swap with SuperSAM** (`28780885112439129_1.mp4`, `"Replace the doll with police cat."`) — `f=0..140` police cat held by original hands in original bedroom, zero garage leak.
8. **10-second multi-shot drama close-up** (`shots_5.mp4`, `243` frames @ `0.25 MP`, `"Replace the man with the bearded man."`) — end-to-end swap across bust, extreme eye close-up, walking suit, and profile with exact lip-sync & zero flicker.
9. **Native High-Resolution (`0.50 MP` = `544×928` & `1.0 MP` = `736×1344`)** — clean native HD swap with both **Pika Flex (6-step `lcm`)** and **Base MiniMax-H3 without any LoRA (20-step `euler+simple`, `cfg=2.0`)**, zero OOM, zero upscaling.
10. **Multi-person rock concert swap** (`shots_14.mp4`, `"Replace the guitarist with the redhead woman."`) — swaps lead guitarist playing Gibson SG across camera cuts while leaving the bassist and drummer untouched.
11. **Extreme top-down skateboarding angle** (`23643966789752865.mp4`) — swaps skater cleanly from extreme overhead perspective while keeping board, shoes, and asphalt intact.
12. **Multi-sampler compatibility (`DMAD 8-step euler+beta` & `Base 20-step euler+simple`)** — validated with `sigma`-based `auto_scale`.

