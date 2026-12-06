# SACQ quickstart

## Setup

From the source checkout, use Linux x86_64 with an NVIDIA GPU, driver, CUDA toolkit, C++ compiler, Python 3.10+, Git, curl and uv. The Spatial example used an RTX 4090 and CUDA toolkit 12.4. Allow about 30 GB for its inputs and cache, plus space for the policy environment. Sign in with access to [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B).

```bash
work="$PWD/../sacq-spatial"
bash tools/setup_gr00t.sh "$work"
source "$work/policy/bin/activate"
python -c 'from huggingface_hub import login; login()'
```

<a id="generate-actions-with-gr00t-n17-on-gpu"></a>

## Run the Spatial policy

Generate an action chunk from the bundled observation. The first call downloads the weights. Each run writes named arrays to `actions.npz` and their shapes to `result.json` in a fresh output directory.

```bash
bash examples/spatial_action.sh "$work" "$work/action-1"
```

### Use your own observation

Provide two 256 × 256 RGB images, the measured LIBERO end-effector pose and both gripper joint positions from the same observation. Replace the example values below.

```bash
python -m gr00t_libero.request_io \
    --image front.png --wrist-image wrist.png \
    --pose 0.42 0.10 0.23 0.0 1.57 0.0 --gripper 0.02 -0.02 \
    --instruction "Pick up the bowl" --output "$work/my-observation.msgpack"
bash examples/spatial_action.sh "$work" "$work/my-action" "$work/my-observation.msgpack"
```

In Python, load the policy once and call `get_action` with each LIBERO observation dictionary. This example reads the bundled observation.

```python
from pathlib import Path
from sacq.gr00t import load_policy, read_request

work = Path("../sacq-spatial")
policy = load_policy(work / "inputs", workspace=work / "workspace")
obs = read_request((work / "inputs/request.msgpack").read_bytes())["observation"]
actions = policy.get_action(obs)
```

## Quantize your GR00T checkpoint

Use a GR00T N1.7 BF16 checkpoint for LIBERO Panda. Download the four calibration suites once, then reuse the public 2-bit allocation to fit and calibrate your checkpoint. The indices below are example positions in each training split. The Cosmos processor downloads on demand, or supply a local copy with `--processor PATH`.

```bash
python -m gr00t_libero.download_calibration --output "$work/calibration"
python -m gr00t_libero.quantize \
    --workspace "$work/workspace" --data-root "$work/calibration" \
    --suite libero_spatial --model /path/to/your/checkpoint \
    --fit-train-indices 0-15 --output "$work/quantized"
```

Open `$work/quantized/bundle` with the same Python API, or run its included observation on the command line.

```bash
python -m gr00t_libero.inference --workspace "$work/workspace" \
    --bundle "$work/quantized/bundle" --output "$work/quantized-action"
```

By default, quantization uses the visible GPUs on one host. Use `--gpus 1` for a single GPU or `CUDA_VISIBLE_DEVICES` to select devices. Each worker needs room for the policy. Calibration uses up to six devices for a global batch of six. Use `--prepare-only` with a separate output directory to check inputs on CPU.

### Search for a new allocation

Place the four checkpoints under `$models/{libero_spatial,libero_object,libero_goal,libero_10}`. The search shares Spatial language codebooks and exports the selected suite. Choose 16 training requests per suite for fitting and 10 more for search. Indices start at zero.

```bash
python -m gr00t_libero.quantize \
    --workspace "$work/workspace" --data-root "$work/calibration" \
    --suite libero_spatial --allocation search --models-root "$models" \
    --fit-train-indices 0-15 --search-train-indices 16-25 --output "$work/searched"
```

## Try the quantization code on CPU

Run the [single-layer example](examples/cpu_pipeline.py) in a separate environment to fit a codebook, reassign indices and calibrate scales.

```bash
uv venv --python 3.11 ../sacq-cpu
source ../sacq-cpu/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e .
python -m examples.cpu_pipeline
```
