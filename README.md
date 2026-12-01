# SACQ: Structure-Aware Codebook Quantization for Ultra-Low-Bit Vision-Language-Action Models

Haesung Lee and Insu Han · KAIST

[Paper](https://arxiv.org/abs/2610.41408) · [Project page](https://haesunglee116.github.io/SACQ_page/) · [Quickstart](QUICKSTART.md) · [Downloads](https://github.com/haesunglee116/SACQ/releases)

SACQ compresses vision-language-action policies by fitting codebooks to the role of each projection and allocating bits according to their effect on the predicted action. This repository provides the GR00T N1.7 implementation, LIBERO calibration data, and inference examples for quantized policies.

## Quickstart

Generate an action chunk from a saved LIBERO Spatial observation batch using GR00T N1.7 W1.5A16. The example runs on an NVIDIA GPU without starting the simulator. Follow the [one-time setup and model access instructions](QUICKSTART.md), then run these commands from the repository root:

```bash
work="$PWD/../sacq-spatial"
source "$work/policy/bin/activate"
bash examples/spatial_action.sh "$work" "$work/action-example"
```

The script downloads the pinned inputs, verifies their hashes, and prints `COMPLETE` after inference. In `$work/action-example/`, open `actions.npz` for the named action arrays and `result.json` for their shapes and input identities. Use a new output directory for each run.

## Available artifacts

| Artifact | What you can do with it | Download or source |
|---|---|---|
| GR00T N1.7 · LIBERO Spatial · W1.5A16 | Generate decoded actions from the released observation batch. | [Spatial inference bundle](https://github.com/haesunglee116/SACQ/releases/tag/inference-spatial-v1) |
| GR00T N1.7 · LIBERO-10 · W1.5A8 | Check the action output and measure inference latency on a fixed input with the RTX 4090 kernel configuration. | [A8 inference bundle](https://github.com/haesunglee116/SACQ/releases/tag/inference-a8-v1) |
| LIBERO calibration observations | Load 576 training and 64 validation requests per suite for Spatial, Object, Goal, and Long. | [Four suite archives](https://github.com/haesunglee116/SACQ/releases/tag/calibration-v1) · [File manifest](data/libero_calibration/manifest.json) |
| GR00T–LIBERO quantization pipeline | Run fitting, mixed-bit allocation, index reassignment, and action calibration with the required model and calibration inputs. | [Pipeline code](gr00t_libero/) · [SACQ2 preset](gr00t_libero/presets/gr00t_libero_sacq2_seed17.json) |

The public pipeline currently supports GR00T N1.7 on LIBERO. The paper also reports SimplER and OpenVLA-OFT experiments.

## Method

![SACQ pipeline from structure-aware codebook fitting through mixed-bit allocation to index reassignment and action calibration](https://haesunglee116.github.io/SACQ_page/assets/method-overview.png)

1. **Structure-aware codebook fitting.** Fit each layer's codebook using a metric derived from the projection's role. For example, the query metric accounts for how weight errors perturb attention logits. [Codebook fitting](sacq/vector_quantization.py)
2. **Action-aware mixed-bit allocation.** Measure how much the final decoded action changes when one layer moves to its next lower-precision state. Use the increase in action error per bit saved to select a layer. [Allocation code](gr00t_libero/sources/libero_pro_eval/coord_descent_final_multisuite_2026_08_24.py)
3. **Post-quantization refinement.** Reassign codeword indices with second-order error compensation. Then freeze the indices and optimize the codebooks and row-group scales against the BF16 policy's decoded actions. [Index reassignment](sacq/index_correction.py) · [Action calibration](gr00t_libero/sources/libero_pro_eval/quantization_analysis/workshop_metricv2_calibration_20260919/source/train_centroid_ft_2026_08_05.py)

## Citation

```bibtex
@misc{lee2026sacq,
  title         = {SACQ: Structure-Aware Codebook Quantization for
                   Ultra-Low-Bit Vision-Language-Action Models},
  author        = {Lee, Haesung and Han, Insu},
  year          = {2026},
  eprint        = {2610.41408},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.41408}
}
```

## License

Original SACQ code is licensed under Apache-2.0. Third-party components and model artifacts retain their respective licenses. [License](LICENSE) · [Third-party notices](third_party/NOTICES.md)
