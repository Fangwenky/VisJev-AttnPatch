# VisJev-AttnPatch

VisJev-AttnPatch is a coordinate-free GUI grounding readout that reuses pretrained mid-upper-layer \(Q/K\) projections, routes multi-head pointer maps, and refines continuous click coordinates with a \(3\times3\) sub-patch readout. It emits zero decoded coordinate tokens and supports learned abstention, confidence-verified local zoom (CV-Zoom), and tiled 4K routing.

## Protocol labels

- **SS80-selected / WaveUI-calibrated**: checkpoint selection used 80 ScreenSpot-v2 samples; Platt scaling and threshold selection used disjoint WaveUI validation data. This is **not** zero-exposure.
- **WaveUI-only zero-exposure**: no ScreenSpot-v2 samples were used for training, checkpoint selection, or calibration.
- **held-out n=1192**: evaluation subset excluding the 80 SS80 samples; not a training protocol.
- **test_sweep**: the operating point was selected by sweeping the test benchmark and is therefore not a validation-selected result.

## Main results (NVIDIA L4)

| Backbone / method | Split | Accuracy | Mean latency | Notes |
|---|---:|---:|---:|---|
| Qwen2.5-VL-3B AR | full 1272 | 80.27% | 2061.6 ms | same-split AR baseline |
| VisJev-Qwen3B SP | full 1272 | 81.92% | 519.5 ms | SS80-selected; difference vs AR not significant after Holm correction |
| VisJev-Qwen3B Naive / CV-Zoom | full 1272 | 83.57% / 84.59% | 762.3 ms | SS80-calibrated, theta 0.85 |
| VisJev-Qwen3B CV-Zoom | full 1272 | 85.14% | 895.3 ms | SS80-selected / WaveUI-calibrated, theta 0.75 |
| Qwen2.5-VL-7B AR | matched 300 | 79.33% | 3011.7 ms | matched split |
| VisJev-Qwen7B SP | matched 300 | 86.00% | 442.6 ms | WaveUI-only zero-exposure |
| VisJev-Qwen7B CV-Zoom | matched 300 | 88.00% | 811.2 ms | WaveUI-only zero-exposure |
| VisJev-Qwen7B SP / CV-Zoom | full 1272 | 83.88% / 87.03% | 442.6 / 811.2 ms | WaveUI-only zero-exposure |
| VisJev-InternVL3 SP / CV-Zoom | full 1272 | 76.65% / 78.54% | 214.4 / 323.0 ms | SS80-calibrated; theta 0.90 is a test sweep point |

**CV-Zoom scope.** CV-Zoom significantly improves over single-pass readout, but its overall gain over naive cropping is not statistically significant (Qwen3B: +1.02 pp, Holm p=0.124; Qwen7B: +1.02 pp, Holm p=0.213). The evidence supports a context-loss safeguard on predefined platform analyses, not a universal accuracy improvement over naive zoom.

## Checkpoints

See [checkpoints/README.md](checkpoints/README.md) for the full list, SHA-256 hashes, sidecar calibration parameters, and protocol labels. The release includes primary checkpoints, Qwen7B/InternVL3 seed checkpoints, and the Qwen3B AR-LoRA baseline.

## Quickstart

```bash
pip install -r requirements-lock.txt

python inference.py \
  --checkpoint checkpoints/visjev_phase6_best.pt \
  --image screenshot.png \
  --instruction "Click the search icon"

python inference.py \
  --checkpoint checkpoints/visjev_qwen7b_zeroexp_best.pt \
  --image screenshot.png \
  --instruction "Click the search icon"

python inference.py \
  --checkpoint checkpoints/visjev_phase6_best.pt \
  --image screenshot_4k.png \
  --instruction "Toggle grid snap" \
  --tiled_4k \
  --verify_4k_zoom
```

`inference.py` reads the same-stem JSON sidecar for Platt parameters and the default zoom threshold. The primary 3B checkpoint defaults to the SS80-selected / WaveUI-calibrated operating point (theta 0.75); use `--zoom_thresh 0.85` for the fixed SS80-calibrated operating point.

## Reproducibility

- `results/LOCKED_MANIFEST.json`: checkpoint and result hashes.
- `results/canonical/`: canonical index, claim-source map, and consistency reports.
- `results/run_provenance.json`: dataset/model revisions and code-tree hash.
- `results/`: per-sample vectors and analysis outputs for the main comparisons.
- `requirements-lock.txt`: exact package versions used for the final L4 runs.

Validate locally with:

```bash
python acl2027/anonymous_code/check_consistency.py --strict
```

The strict checker permits explicitly deprecated legacy entries but fails on any `needs_rerun` entry or provenance/consistency error.

## Closed-loop scope

The paper reports offline oracle-state Multimodal-Mind2Web grounding separately from a small real-playwright MiniWoB++ study. MiniWoB++ uses 20 click-only episodes and is not OSWorld or live Mind2Web. The 20-episode success difference is not statistically significant.

## License

Code is released under Apache License 2.0. Checkpoints are adapter+head artifacts; use of the underlying models and datasets remains subject to their respective licenses.
