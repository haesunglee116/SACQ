# SACQ: Structure-Aware Codebook Quantization for Ultra-Low-Bit Vision-Language-Action Models

Haesung Lee and Insu Han · KAIST

[Paper](https://arxiv.org/abs/2610.41408) · [Project page and results](https://haesunglee116.github.io/SACQ_page/) · [Quickstart](QUICKSTART.md) · [Downloads](https://github.com/haesunglee116/SACQ/releases)

SACQ compresses vision-language-action policies by fitting codebooks to the role of each projection and allocating bits according to their effect on the predicted action. This repository provides the GR00T N1.7 implementation, LIBERO calibration data, and inference examples for quantized policies.

## Quickstart

Generate an action chunk from a saved LIBERO Spatial observation batch using GR00T N1.7 W1.5A16. The example runs on an NVIDIA GPU without starting the simulator. Follow the [one-time setup and model access instructions](QUICKSTART.md), then run these commands from the repository root:

```bash
work="$PWD/../sacq-spatial"
source "$work/policy/bin/activate"
bash examples/spatial_action.sh "$work" "$work/action-example"
```

The script downloads the pinned inputs, verifies their hashes, and prints `COMPLETE` after inference. In `$work/action-example/`, open `actions.npz` for the named action arrays and `result.json` for their shapes and input identities. To use your images, pose and instruction, follow [Use your own observation](QUICKSTART.md#use-your-own-observation).

## Available artifacts

| Artifact | What you can do with it | Download or source |
|---|---|---|
| GR00T N1.7 · LIBERO Spatial · W1.5A16 | Generate decoded actions from the example or your own LIBERO observation. | [Spatial inference bundle](https://github.com/haesunglee116/SACQ/releases/tag/inference-spatial-v1) |
| GR00T N1.7 · LIBERO-10 · W1.5A8 | Check the action output and measure inference latency on a fixed input with the RTX 4090 kernel configuration. | [A8 inference bundle](https://github.com/haesunglee116/SACQ/releases/tag/inference-a8-v1) |
| LIBERO calibration observations | Load 576 training and 64 validation requests per suite for Spatial, Object, Goal, and Long. | [Four suite archives](https://github.com/haesunglee116/SACQ/releases/tag/calibration-v1) · [File manifest](data/libero_calibration/manifest.json) |
| GR00T–LIBERO quantization pipeline | Run fitting, mixed-bit allocation, index reassignment, and action calibration with the required model and calibration inputs. | [Pipeline code](gr00t_libero/) · [SACQ2 preset](gr00t_libero/presets/gr00t_libero_sacq2_seed17.json) |

To try the quantization code locally, run the [CPU example](QUICKSTART.md#try-the-quantization-code-on-cpu). It fits a codebook for one linear layer, reassigns its indices, and calibrates the codebook and scales. To use your GR00T checkpoints and calibration inputs, follow [Quantize your GR00T checkpoint](QUICKSTART.md#quantize-your-gr00t-checkpoint) to export an inference bundle using one or more GPUs.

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
