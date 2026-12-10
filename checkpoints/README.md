# VisJev checkpoints

Each checkpoint has a same-stem JSON sidecar with its evaluation protocol, Platt parameters, default CV-Zoom threshold, SHA-256, byte size, and backbone revision. `inference.py` reads the sidecar automatically.

| Checkpoint | Backbone | Protocol | MiB | SHA-256 |
|---|---|---|---:|---|
| `visjev_internvl3_2b_best.pt` | OpenGVLab/InternVL3-2B-hf | SS80-selected/calibrated | 22.02 | `f9bf3c041e4764913cf3c92fdcd8e9b4b2532285f2b2e66d8dc1a0576a9ecdb9` |
| `visjev_internvl3_2b_seed2027.pt` | OpenGVLab/InternVL3-2B-hf | SS80-selected/calibrated | 22.02 | `2df25eccb0f06400809cb7362aa2f294287efde517bb6d7304c5d9f636b5605a` |
| `visjev_internvl3_2b_seed3407.pt` | OpenGVLab/InternVL3-2B-hf | SS80-selected/calibrated | 22.02 | `b439ca0ff7601ff5064b34d6724732772e12999862f2c82b35bbcbe1264c7d41` |
| `visjev_phase6_best.pt` | Qwen/Qwen2.5-VL-3B-Instruct | SS80-selected/WaveUI-calibrated | 29.08 | `e47017710bdc44872e98270c40f6f4f49a4b008865154f45da2653372d77f3b8` |
| `visjev_qwen3b_ar_lora_seed108.pt` | Qwen/Qwen2.5-VL-3B-Instruct | WaveUI-only AR-LoRA baseline | 18.80 | `03972e98438b12c14c9aac91fb7bd3d7db07087c97d300901a8eafbc8bb70eed` |
| `visjev_qwen3b_zeroexp_s108.pt` | Qwen/Qwen2.5-VL-3B-Instruct | WaveUI-only zero-exposure | 24.38 | `83d63d4f1b1e5e4ca44f81660e32c89d4031b37604b3cb474d951bd410950122` |
| `visjev_qwen7b_zeroexp_best.pt` | Qwen/Qwen2.5-VL-7B-Instruct | WaveUI-only zero-exposure | 34.50 | `789ffee6db3d4ff8cd78d8854645694eec663437930936ecec648f4dd9b44cab` |
| `visjev_qwen7b_zeroexp_seed2027.pt` | Qwen/Qwen2.5-VL-7B-Instruct | WaveUI-only zero-exposure | 34.50 | `5c17563f3f5d26034f7c5962b2aab4c851cd90e25f98e0e14106fe594705f34d` |
| `visjev_qwen7b_zeroexp_seed3407.pt` | Qwen/Qwen2.5-VL-7B-Instruct | WaveUI-only zero-exposure | 34.50 | `80cb3665c55a79ea48e2633dd6e4ef4a7c847507d1a1b84eacc2558913882afd` |

## Protocol definitions

- `SS80-selected / WaveUI-calibrated`: checkpoint selection used 80 ScreenSpot-v2 samples, then Platt fitting and threshold selection used disjoint WaveUI validation data. This is **not** zero-exposure.
- `WaveUI-only zero-exposure`: no ScreenSpot-v2 samples were used for training, checkpoint selection, or calibration.
- `SS80-selected / calibrated`: checkpoint selection and calibration used ScreenSpot-v2 samples; any test-sweep threshold is labeled in the sidecar.
- `WaveUI-only AR-LoRA baseline`: autoregressive coordinate-generation baseline trained on the same 1,200 WaveUI samples; it does not use the VisJev QK-pointer readout.

## Inference notes

The primary Qwen3B checkpoint defaults to theta 0.75 (SS80-selected / WaveUI-calibrated). Use `--zoom_thresh 0.85` for the fixed SS80-calibrated operating point. The 4K crop is unconditional unless `--verify_4k_zoom` is passed.
