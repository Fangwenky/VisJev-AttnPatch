---
license: apache-2.0
base_model:
  - Qwen/Qwen2.5-VL-3B-Instruct
  - Qwen/Qwen2.5-VL-7B-Instruct
  - OpenGVLab/InternVL3-2B-hf
datasets:
  - agentsea/wave-ui-25k
  - lmms-lab/ScreenSpot-v2
  - HongxinLi/ScreenSpot-Pro
  - osunlp/Multimodal-Mind2Web
tags:
  - computer-use
  - gui-grounding
  - vision-language-model
  - coordinate-free
  - calibration
---

# VisJev-AttnPatch Checkpoints

Lightweight LoRA + readout-head checkpoints for coordinate-free GUI grounding. Each checkpoint has a same-stem JSON sidecar containing its protocol, Platt parameters, default zoom threshold, SHA-256, byte size, and backbone revision.

## Primary checkpoints

| Checkpoint | Backbone | Protocol | Full ScreenSpot-v2 SP | CV-Zoom | Mean latency SP / CV |
|---|---|---|---:|---:|---:|
| `visjev_phase6_best.pt` | Qwen2.5-VL-3B | SS80-selected / WaveUI-calibrated | 81.92% | 85.14% (theta 0.75) | 519.5 / 895.3 ms |
| `visjev_qwen7b_zeroexp_best.pt` | Qwen2.5-VL-7B | WaveUI-only zero-exposure | 83.88% | 87.03% (theta 0.85) | 442.6 / 811.2 ms |
| `visjev_internvl3_2b_best.pt` | InternVL3-2B | SS80-selected / calibrated | 76.65% | 78.54% (theta 0.90, test sweep) | 214.4 / 323.0 ms |

The Qwen3B primary checkpoint is **not** zero-exposure: SS80 was used for checkpoint selection before WaveUI recalibration. The Qwen7B checkpoint used no ScreenSpot-v2 samples for selection or calibration.

## Additional released checkpoints

- `visjev_qwen3b_zeroexp_s108.pt`: WaveUI-only zero-exposure Qwen3B seed 108.
- `visjev_qwen7b_zeroexp_seed2027.pt`, `visjev_qwen7b_zeroexp_seed3407.pt`: Qwen7B seed checkpoints.
- `visjev_internvl3_2b_seed2027.pt`, `visjev_internvl3_2b_seed3407.pt`: InternVL3 seed checkpoints.
- `visjev_qwen3b_ar_lora_seed108.pt`: matched-data autoregressive coordinate-generation baseline; not a VisJev QK-pointer checkpoint.

## Calibration and inference

`inference.py` reads the sidecar automatically. If a sidecar is absent, Platt parameters must be passed explicitly. CV-Zoom accepts a crop only when local concentration improves and the crop does not trigger abstention. The 4K path is tiled routing with optional verification via `--verify_4k_zoom`; without that flag, the 4x zoom remains unconditional.

## Evaluation scope

- ScreenSpot-v2 full benchmark: 1,272 samples; matched subset: 300 samples; held-out subset: 1,192 samples.
- ScreenSpot-Pro: first 200 4K samples; published full-benchmark baseline numbers are not matched to this subset.
- Multimodal-Mind2Web: offline oracle-state grounding, not closed-loop task success.
- MiniWoB++: 20 real-playwright click-only episodes; success difference is not statistically significant and this is not OSWorld/live Mind2Web.

## CV-Zoom claim boundary

CV-Zoom significantly improves over single-pass readout, but not over naive cropping overall (Qwen3B Holm p=0.124; Qwen7B Holm p=0.213). The supported claim is a conservative context-loss safeguard, especially in predefined mobile platform analyses.

## License

Code: Apache License 2.0. Underlying models and datasets retain their respective licenses.
