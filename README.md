# Object Wiper

This is an unofficial implementation of [Object-WIPER: Training-Free Object and Associated Effect Removal in Videos](https://arxiv.org/abs/2601.06391).

Object Wiper removes selected objects from videos using SAM2 for mask propagation and HunyuanVideo for diffusion-based video inpainting. Object-WIPER is a training-free method: it inverts the input video into the diffusion model's latent trajectory, then denoises with an edit prompt and removal mask so the selected object is replaced by plausible content. Here we mark the object in the first frame, the mask is propagated through the clip, and the Hunyuan pass removes the selected object plus optional associated effects such as shadows, reflections, or splashes.

## Demo Comparisons

These examples compare the source clips, the paper authors' published Object-WIPER results, and outputs from this unofficial repo implementation.

### Dog Splash

<div align="center">
  <table>
    <tr>
      <th>Input</th>
      <th>Paper Author Result</th>
      <th>Repo Result</th>
    </tr>
    <tr>
      <td><a href="test-materials/dog_splash.mp4"><img src="demos/previews/dog_splash-input.gif" alt="Dog splash input" width="260"></a></td>
      <td><a href="demos/paper-author-results/dog_4_1_pred.mp4"><img src="demos/previews/dog_splash-paper.gif" alt="Dog splash paper author result" width="260"></a></td>
      <td><a href="demos/repo-results/dog_splash.mp4"><img src="demos/previews/dog_splash-repo.gif" alt="Dog splash repo result" width="260"></a></td>
    </tr>
  </table>
</div>

[input](test-materials/dog_splash.mp4) | [paper author result](demos/paper-author-results/dog_4_1_pred.mp4) | [repo result](demos/repo-results/dog_splash.mp4)

### Egret

<div align="center">
  <table>
    <tr>
      <th>Input</th>
      <th>Paper Author Result</th>
      <th>Repo Result</th>
    </tr>
    <tr>
      <td><a href="test-materials/egret_1_1.mp4"><img src="demos/previews/egret-input.gif" alt="Egret input" width="260"></a></td>
      <td><a href="demos/paper-author-results/egret_1_1_pred.mp4"><img src="demos/previews/egret-paper.gif" alt="Egret paper author result" width="260"></a></td>
      <td><a href="demos/repo-results/egret.mp4"><img src="demos/previews/egret-repo.gif" alt="Egret repo result" width="260"></a></td>
    </tr>
  </table>
</div>

[input](test-materials/egret_1_1.mp4) | [paper author result](demos/paper-author-results/egret_1_1_pred.mp4) | [repo result](demos/repo-results/egret.mp4)

### Couple

<div align="center">
  <table>
    <tr>
      <th>Input</th>
      <th>Repo Result</th>
    </tr>
    <tr>
      <td><a href="test-materials/couple_1_1.mp4"><img src="demos/previews/couple-input.gif" alt="Couple input" width="320"></a></td>
      <td><a href="demos/repo-results/couple.mp4"><img src="demos/previews/couple-repo.gif" alt="Couple repo result" width="320"></a></td>
    </tr>
  </table>
</div>

[input](test-materials/couple_1_1.mp4) | [repo result](demos/repo-results/couple.mp4)

### Penguin

<div align="center">
  <table>
    <tr>
      <th>Input</th>
      <th>Repo Result</th>
    </tr>
    <tr>
      <td><a href="test-materials/penguin_1_1.mp4"><img src="demos/previews/penguin-input.gif" alt="Penguin input" width="320"></a></td>
      <td><a href="demos/repo-results/penguin.mp4"><img src="demos/previews/penguin-repo.gif" alt="Penguin repo result" width="320"></a></td>
    </tr>
  </table>
</div>

[input](test-materials/penguin_1_1.mp4) | [repo result](demos/repo-results/penguin.mp4)

## Key differences from the paper:

- This repo uses first-frame positive points with SAM2 propagation instead of requiring a user-provided object mask for every frame.
- Associated-effect localization follows the paper's broad two-stage idea: first use text-to-video attention to propose likely effect regions, then use video-token self-attention to expand from those proposals to nearby or visually linked regions. In this repo that collection is wired to MMDiT steps `{6, 7, 10}`, matching the paper schedule called out for associated-effect masks.
- Text-token selection is approximate. The paper describes selecting the tokens that name the object and its associated effect; this repo finds those tokens by matching explicit `--object-query-terms` and `--effect-query-terms`, or by heuristically extracting terms from the removal part of the prompt. If no useful text-token match is found, the code falls back to attention from the selected object-mask tokens instead of failing the run.
- Proposal refinement includes extra guardrails beyond the paper description. Object and effect proposals can be linked through object-mask self-attention, combined with effect-token attention, and gated so the mask grows toward regions that look connected to the selected object rather than every high-attention background token.
- Final associated-effect scores combine two signals: self-attention response, meaning how strongly each video token attends to the proposed object/effect region, and normalized cross-attention heat, meaning how strongly each token was highlighted by the object/effect text terms within its frame.
- Thresholding decides which extra tokens outside the object should be added to the removal mask. The code first ignores the "core" SAM2 object tokens and looks only at "non-core" tokens, meaning nearby background/effect candidates such as shadows, reflections, or splashes. For each frame it uses Otsu thresholding, an automatic histogram method that picks a cutoff between low attention scores and high attention scores without a manually chosen number. After computing one cutoff per frame, the implementation reuses the lowest cutoff for every frame. That makes the effect mask more permissive: faint but repeated effects are less likely to be dropped from the mask, so they are more likely to be removed by the inpainting pass.
- The final latent mask can be spatially smoothed or dilated. That means the selected token mask may be expanded slightly before inpainting so thin effects and token-grid boundary artifacts are covered more reliably.
- Diagnostics use local PSNR/SSIM/flicker-style helpers and metadata summaries, not the paper's full official evaluation protocol.

The project is designed to run full inference on Modal GPUs. Local setup is useful for lightweight validation and diagnostics.

## Features

- SAM2 mask propagation across the input video
- HunyuanVideo RF inversion and denoising for video inpainting
- Optional query terms for associated effects
- Mask preview video, point preview image, and JSON metadata for each run
- Lightweight local preflight checks for implementation wiring

## Repository Layout

| Path                                     | Purpose                                                                    |
| ---------------------------------------- | -------------------------------------------------------------------------- |
| `modal_app.py`                           | Modal entrypoint and CLI actions                                           |
| `hunyuan-video/hyvideo/object_wiper*.py` | Object Wiper pipeline, Hunyuan editor, mask handling, and SAM2 integration |
| `scripts/`                               | Local preflight and utility scripts                                        |
| `test-materials/`                        | Small sample videos for tests                                              |
| `points-files/`                          | Sample point JSON files for the included videos                            |
| `quality_metrics.py`                     | Local quality and diagnostics helpers                                      |

Generated run artifacts are written to `outputs/`, which is intentionally ignored by git.

## Requirements

- Python 3.10+
- Modal account and CLI
- Hugging Face token with access to the required model assets
- GPU capacity on Modal for full Hunyuan inference
- `ffmpeg` for video processing

The Modal image installs the heavy runtime dependencies and model-side packages. A local virtual environment is only needed for lightweight development checks.

## Setup

If running outside specified devcontainer, install local development dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev-local.txt
```

Configure Modal:

```bash
modal setup
```

Create a Hugging Face access token and add it to Modal as a secret named `HF_TOKEN`.

1. In Hugging Face, create a read token from `Settings > Access Tokens`.
2. Add the token to Modal:

```bash
modal secret create HF_TOKEN HF_TOKEN=hf_your_token_here
```

Verify the secret exists:

```bash
modal secret list
```

The Modal app is configured with `modal.Secret.from_name("HF_TOKEN")`, so the secret must be named exactly `HF_TOKEN`. Do not commit the token to this repository or put it in `README.md`, `.env`, or shell history.

Deploy the Modal app:

```bash
modal deploy modal_app.py
```

## Quick Start

Use the included penguin example:

```bash
modal run --detach modal_app.py::main \
  --action run \
  --input-video test-materials/penguin_1_1.mp4 \
  --source-prompt "shallow water beach" \
  --target-prompt "remove the penguin and its reflection" \
  --points-file points-files/penguin_1_1-points.json \
  --object-query-terms "penguin" \
  --effect-query-terms "reflection"
```

Use `modal run --detach` for inference jobs so the run can continue if your local terminal disconnects.

To create points for your own video:

1. Open https://www.fuzzpuppy.com/image-coordinate-finder.
2. Upload your video.
3. Click one or more positive points on the object you want to remove.
4. Download the JSON file.
5. Put the JSON file in `points-files/`, for example `points-files/my-video-points.json`.

Then reference that file when running inference:

```bash
modal run --detach modal_app.py::main \
  --action run \
  --input-video path/to/my-video.mp4 \
  --source-prompt "description of the background scene to preserve" \
  --target-prompt "remove the selected object and its visible effects" \
  --points-file points-files/my-video-points.json \
  --object-query-terms "object-name" \
  --effect-query-terms "shadow,reflection"
```

Ad hoc files in `points-files/` are ignored by git, except for the sample point files included with this repository.

Included examples:

| Example    | Video                            | Points                                 |
| ---------- | -------------------------------- | -------------------------------------- |
| Cat        | `test-materials/cat_1_3.mp4`     | `points-files/cat_1_3-points.json`     |
| Couple     | `test-materials/couple_1_1.mp4`  | `points-files/couple_1_1-points.json`  |
| Dog splash | `test-materials/dog_splash.mp4`  | `points-files/dog_splash-points.json`  |
| Penguin    | `test-materials/penguin_1_1.mp4` | `points-files/penguin_1_1-points.json` |

## CLI Actions

`modal_app.py::main` supports one action:

| Action | Description                              |
| ------ | ---------------------------------------- |
| `run`  | Runs the Hunyuan object-removal pipeline |

Common run options:

| Option                 | Description                                                         |
| ---------------------- | ------------------------------------------------------------------- |
| `--input-video`        | Input video path                                                    |
| `--source-prompt`      | Description of the background scene to preserve                     |
| `--target-prompt`      | Removal-focused edit instruction                                    |
| `--points-file`        | JSON file containing positive points, usually under `points-files/` |
| `--object-query-terms` | Comma-separated object terms for attention guidance                 |
| `--effect-query-terms` | Comma-separated associated-effect terms                             |
| `--infer-steps`        | Hunyuan inference steps, default `25`                               |
| `--diagnostics`        | Include expanded diagnostics in metadata; disabled by default       |

### Diagnostics

Every run writes a JSON metadata file with the main run settings, artifact names, mask statistics, quality summary, and compact Hunyuan diagnostics.

Pass `--diagnostics` when you want a deeper postmortem. This adds heavy per-step mask schedules, exact token-mask summaries, and per-frame or per-segment quality breakdowns. It is useful when debugging why an object, shadow, reflection, or other associated effect was not removed, but it can make the JSON file much larger.

To enable expanded diagnostics, add `--diagnostics`:

```bash
modal run --detach modal_app.py::main \
  --action run \
  --input-video test-materials/penguin_1_1.mp4 \
  --source-prompt "shallow water beach" \
  --target-prompt "remove the penguin and its reflection" \
  --points-file points-files/penguin_1_1-points.json \
  --object-query-terms "penguin" \
  --effect-query-terms "reflection" \
  --diagnostics
```

## Prompt Guidance

Use `--source-prompt` to describe the scene you want to preserve. Avoid naming the object you are removing in the source prompt when possible.

Use `--target-prompt` to describe the removal. Include the object and any effects that should disappear:

```text
remove the dog and its shadow and splash
```

If the object has visible effects, pass them explicitly with `--effect-query-terms`:

```bash
--object-query-terms "dog" \
--effect-query-terms "shadow,splash,reflection"
```

## Outputs

Each run downloads artifacts into `outputs/`:

| Artifact       | Description                  |
| -------------- | ---------------------------- |
| `*.mp4`        | Edited video                 |
| `*_mask.mp4`   | Mask-debug video             |
| `*_points.png` | First-frame point preview    |
| `*.json`       | Run metadata and diagnostics |

Summarize one or more metadata files:

```bash
python scripts/summarize_run_diagnostics.py outputs/<run>.json
```

## Local Preflight

Run a fast local check before starting GPU jobs:

```bash
.venv/bin/python scripts/hunyuan_preflight.py
```

This validates implementation wiring and value-copy mechanics without running full inference.

## Notes

This repository includes upstream HunyuanVideo code and installs SAM2 from the official upstream repository when building the Modal image. See the license file in `hunyuan-video/` for the license for HunyuanVideo. [SAM2](https://github.com/facebookresearch/sam2) is subject to the Apache 2.0 license. The SAM 2 code and model release from Meta are provided under the Apache 2.0 license. Refer to their [repo](https://github.com/facebookresearch/sam2) for any dependencies.

Full inference is compute intensive. Start with a short clip when validating a new environment or prompt.
