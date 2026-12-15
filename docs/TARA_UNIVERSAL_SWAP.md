# TARA-H3 Universal Video Swap (Plato's Key + OWLv2/V-JEPA 2 + Local Mass Control)

Training-free, zero-manual-mask, single-line-prompt **universal video object & character swap** for **MiniMax-H3 Ref2VA** (`pika_h3_flex_ref2va`) + **TARA-H3** in ComfyUI.

Provide a source video (`<Video 1>`), a reference image (`<Picture 1>`), and a **one-line instruction** (e.g. `"Transform phone into book."`, `"Replace the woman with the pink hair woman"`, `"Replace bottle with orange energy drink can."`). No hand-drawn masks, no LoRA retraining, and no long manual prompts required.

---

## Architecture Overview

```mermaid
flowchart LR
    A["1-Line Instruction<br/>e.g. 'Replace phone with book.'"] --> B["LFH3SwapRoles<br/>Qwen3-VL Plato's Key<br/>(&lt;1 ms CPU)"]
    B -->|source| C1["Option A (Fast):<br/>LFH3VJepa2WhereMap<br/>OWLv2 + V-JEPA 2 L10-14"]
    B -->|source| C2["Option B (Pixel-Perfect):<br/>SuperSAM / SAM 3<br/>-> LFH3MaskToWhereMap"]
    V["Source Video<br/>(TARAH3FitVideo)"] --> C1
    V --> C2
    C1 -->|TARA_WHERE| D["LFH3AutoTimedPrompt<br/>Timed H3 Edit Prompt"]
    C2 -->|TARA_WHERE| D
    C1 -->|TARA_WHERE| E["LFH3LocalMassControl<br/>Per-Token mass_log +<br/>Auto Structure Guidance"]
    C2 -->|TARA_WHERE| E
    B -->|source| E
    D --> F["MiniMaxH3ReferenceToVideo<br/>+ TARA-H3 (CFG 1, 6 steps)"]
    E --> F
```

---

## 1. Qwen3-VL Swap Roles Plato's Key (`LFH3SwapRoles`)

### What it is and why it exists
Instead of asking users to write multi-paragraph structured prompts or running a heavy LLM just to parse `"Replace the woman with the pink hair woman"`, `LFH3SwapRoles` uses a **20.6 MB closed-form Ridge Plato's Key** calibrated directly from **`Qwen3-VL-32B`**'s vocabulary embeddings (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`):

- **HuggingFace repo:** [`Alissonerdx/TE-PK-Minimax-H3`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/main/qwen3vl)
- **Files:**
  - `qwen3vl/h3_swap_roles_qwen3vl_pk.safetensors` (`20.6 MB`: `vocab [151936, 64] fp16`, `projection [576, 512] fp32`, `readout [1089, 3] fp32`)
  - `qwen3vl/tokenizer.json` (`7.0 MB`: exact Qwen3-VL tokenizer verified by SHA-256)
- **Calibration metrics:** `fit = 16,500`, `ridge = 0.005`, **95.5% exact role extraction** (`2,865 / 3,000` validation prompts), **`< 1 ms` on CPU**.
- **Modes:**
  - `contextual` *(default)*: extracts `(source, replacement)` automatically from your 1-line instruction.
  - `manual`: enter `source` and `replacement` directly (useful for multi-word disambiguation like `"man in brown jacket"` or `"snack bag"`).
  - `original`: passes the instruction through untouched.

### Automatic Download (Default) & Manual Placement
- **Automatic:** On first execution, `LFH3SwapRoles` automatically downloads both files from [`Alissonerdx/TE-PK-Minimax-H3`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/main/qwen3vl) into:
  ```text
  ComfyUI/models/platos_keys/qwen3vl/
  ├── h3_swap_roles_qwen3vl_pk.safetensors
  └── tokenizer.json
  ```
- **Manual (offline / pre-install):** Download both files from the links above and place them in `ComfyUI/models/platos_keys/qwen3vl/`. Once present locally, the node never makes a network request.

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
  ├── platos_keys/qwen3vl/
  │   ├── h3_swap_roles_qwen3vl_pk.safetensors
  │   └── tokenizer.json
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

### `LFH3LocalMassControl` (Per-Token `plan.mass_log` + Auto Structure Guidance)
Instead of blurring K/V, suppressing `<Picture 1>`, or blending latents (which cause double-exposure ghosts and color drift), `LFH3LocalMassControl` applies a **1D per-token `plan.mass_log`** inside `minimax_h3_temporal_fast.py`:

- **Outside `where == 0`:** `mass_log = 0.0` — **bit-for-bit identical** to native MiniMax-H3 + TARA-H3 (background, lighting, hands, text, and cutaway shots stay completely untouched).
- **Inside `where == 1` (`auto_scale = True`, default):**
  - **Small/medium objects (`cov < 45%`) & macro product commercials:** `eff_mass = 0.02` across `steps = 0-5` so high-contrast printed labels/logos never reappear on late steps.
  - **Large hero subjects & close-up faces (`is_person` or `cov >= 45%`, non-macro):** smoothly ramps `eff_mass` to `0.55–0.65` on `steps = 0-1` and automatically enables **TARA Structure Guidance (`w = 1.65` at `sigma >= 0.30`)** — locking eyebrows, eye gaze, mouth micro-expressions, hands, and original scene background.
- **Manual override:** Set `auto_scale = False` to control `inside_mass`, `steps`, `structure_guidance`, `sg_sigma_min`, and `pic_boost` directly.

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
