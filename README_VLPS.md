# VLPS: VGM → NRVE → SVLA → CMSR for High-Resolution Fire Monitoring

This document describes the VLPS extension added on top of the YOLO-World
codebase. VLPS implements a two-stage detection and reasoning pipeline for
high-resolution transmission line fire monitoring:

1. **VGM** (Visual Gating Module) performs YOLO-style detection with CBAM and a
   confidence gate to filter easy negative samples.
2. **NRVE** (Native Resolution Visual Encoder) tokenizes the high-resolution
   image with patch embeddings, local window attention, and sparse global
   attention enhanced by 2D rotary positional encoding.
3. **SVLA** (Semantic Visual-Language Alignment) groups tokens in 2×2 windows
   and projects them to the language embedding space.
4. **CMSR** (Cross-Modal Semantic Reasoning) fuses visual and text tokens with
   bidirectional cross attention and transformer refinement to produce textual
   descriptions and risk scores.

## Installation

```bash
pip install -r requirements_vlps.txt
```

The requirements file augments the existing project dependencies with
`transformers`, `timm`, `einops`, `hydra-core`, `accelerate`, and related
packages needed by VLPS modules.

## Repository Layout

```
vlps/
  configs/vlps.yaml        # Hydra configuration with hyper-parameters
  modules/                 # VGM, NRVE, SVLA, CMSR and supporting layers
  tests/test_shapes.py     # Unit tests validating tensor shapes and gating logic
train_vlps.py              # Multi-stage training entry point (Hydra-based)
infer_vlps.py              # Two-stage inference pipeline
README_VLPS.md             # This guide
requirements_vlps.txt      # Additional Python dependencies
```

### YOLO-World Integration

`YOLOWorldDetector` and `YOLOWorldImageDetector` now expose
`register_pre_filter_hook` and internally call a VLPS pre-filter hook (when
present) before executing the normal detection head. Samples rejected by the
hook are short-circuited with empty `InstanceData` objects and metadata fields
`vlps_keep` and `vlps_prefilter_meta` stored in the corresponding data samples.

## Configuration

`vlps/configs/vlps.yaml` holds default hyper-parameters. Important entries
include:

- `model.tau_conf`: confidence threshold for VGM gating.
- `model.patch_size`, `model.D`, `model.heads`, `model.L1`, `model.L2`,
  `model.window_size_tokens`: NRVE design.
- `model.d_h`, `model.d`: SVLA projection dimensions.
- `model.cmsr_L`, `model.cmsr_heads`, `model.dropout`, `model.text_model_name`:
  CMSR transformer parameters.
- `train.stages`: ordered list of stages (`A`, `B`, `C`) executed by
  `train_vlps.py`.
- `train.lambda_det`: weight for the detection loss during end-to-end stage `C`.

All values can be overridden via Hydra command-line overrides, e.g.
`python train_vlps.py train.stages=[B] model.d=512`.

## Training

The training script supports a three-stage regime:

1. **Stage A** – trains the VGM gate (YOLO-style detection) using a lightweight
   BCE objective on synthetic data.
2. **Stage B** – freezes VGM and optimizes NRVE, SVLA, and CMSR with synthetic
   captions and risk labels.
3. **Stage C** – optional end-to-end fine-tuning combining detection and
   reasoning losses.

Run the default pipeline:

```bash
python train_vlps.py
```

Override stages or hyper-parameters with Hydra syntax:

```bash
python train_vlps.py train.stages=[A,B] train.steps_per_epoch=4 model.tau_conf=0.2
```

## Inference

Execute the two-stage inference workflow on a high-resolution image:

```bash
python infer_vlps.py --image path/to/img.jpg --cfg vlps/configs/vlps.yaml --text "描述火情与可能风险"
```

If a checkpoint with VGM/NRVE/SVLA/CMSR weights is available, provide it via
`--weights` (the script expects a dictionary with keys `vgm`, `nrve`, `svla`,
`cmsr`). When the gate rejects the sample, the script terminates early with a
message indicating the absence of fire/smoke.

## Testing

Run the unit tests to validate tensor shapes, RoPE behaviour, grouping logic,
pre-filter gating, and an end-to-end forward pass:

```bash
pytest vlps/tests/test_shapes.py
```

## Data Preparation Notes

The synthetic dataset bundled with the training script serves as a smoke test.
For real-world deployment:

- Prepare high-resolution imagery (e.g., 4K transmission line captures).
- Generate YOLO-style detection annotations for fire/smoke cues used by VGM.
- Provide textual descriptions or templated prompts describing scene context and
  risk categories for CMSR.
- Update `vlps/configs/vlps.yaml` with dataset paths and adjust `train` section
  accordingly.

## Change Summary

- Added VLPS modules under `vlps/modules/` with detailed docstrings and
  type hints.
- Implemented Hydra-based `train_vlps.py` and CLI `infer_vlps.py` covering the
  two-stage pipeline.
- Augmented YOLO-World detectors with VLPS pre-filter hooks.
- Added unit tests, documentation, and dependency listings required to run the
  pipeline.
