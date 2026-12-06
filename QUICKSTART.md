# SACQ quickstart

## Generate actions with GR00T N1.7 on GPU

Run the commands from the SACQ source checkout to generate an action chunk from a saved LIBERO Spatial observation batch using GR00T N1.7.

Use Linux x86_64 with Python 3.10 or newer, an NVIDIA GPU, driver, CUDA development toolkit, C++ compiler, Git, curl and uv. The released W1.5A16 example was validated on RTX 4090 with CUDA toolkit 12.4. Allow about 30 GB for model inputs, cache and intermediates, plus space for the policy environment. The model download requires Hugging Face access to [NVIDIA Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B).

**One-time setup.** Pick a new working directory outside the checkout. The installer creates the pinned Python 3.10.19 policy environment. The source preparer exports the required GR00T revision from the full clone and applies the release overlays.

```bash
work="$PWD/../sacq-spatial"
mkdir -p "$work"
uv build --wheel --out-dir "$work/wheel"
python3 gr00t_libero/environments/install_policy.py \
    --env "$work/policy" --artifacts "$work/build-artifacts" \
    --sacq-wheel "$work"/wheel/sacq_research-*.whl
git clone https://github.com/NVIDIA/Isaac-GR00T.git "$work/Isaac-GR00T"
python3 gr00t_libero/pipeline.py prepare \
    --gr00t-checkout "$work/Isaac-GR00T" --workspace "$work/workspace"
```

**Generate actions.** Activate the policy environment and sign in once with the account that has model access. The example downloads the pinned Spatial inputs, verifies their hashes and runs one inference call.

```bash
source "$work/policy/bin/activate"
python -c 'from huggingface_hub import login; login()'
bash examples/spatial_action.sh "$work" "$work/action-1"
```

A successful run prints `COMPLETE`. Open `$work/action-1/actions.npz` for the named action arrays and `$work/action-1/result.json` for their shapes and input identities. To repeat, reuse the same working directory and choose a fresh output such as `"$work/action-2"`.

### Use your own observation

Pass a saved LIBERO request as the third argument to the same script. To build one request from two 256 × 256 RGB camera images, supply the end-effector pose, both gripper joint positions, and the instruction from the same observation. The values below illustrate the input format. Replace them with your measured values.

```bash
python -m gr00t_libero.request_io \
    --image front.png --wrist-image wrist.png \
    --pose 0.42 0.10 0.23 0.0 1.57 0.0 --gripper 0.02 -0.02 \
    --instruction "Pick up the bowl" --output "$work/my-observation.msgpack"
bash examples/spatial_action.sh "$work" "$work/my-action" "$work/my-observation.msgpack"
```

## Try the quantization code on CPU

From the repository root, create a Python environment and install SACQ. This example uses a generated weight matrix and input activations.

```bash
uv venv --python 3.11 ../sacq-cpu
source ../sacq-cpu/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e .
python -m examples.cpu_pipeline
```

The output shows the layer shape and the reconstruction error before and after calibration. Open [the example](examples/cpu_pipeline.py) to see how to call the codebook fitter, index reassignment, and calibration layer on tensors.

## Quantize your GR00T checkpoint

Use the policy environment and prepared workspace from the one-time setup. This workflow supports GR00T N1.7 BF16 checkpoints with the LIBERO Panda architecture and produces a 2-bit language/action A16 inference bundle for one selected suite. Supply a local inference checkpoint directory and the Cosmos processor. If you ran the Spatial example, its inputs are available at `$work/inputs/model` and `$work/inputs/processor`.

Download and unpack the four calibration archives into a common directory. Each suite supplies 640 ordered requests. The driver checks the input hashes and the train/validation split. [Calibration downloads](https://github.com/haesunglee116/SACQ/releases/tag/calibration-v1)

```bash
mkdir -p "$work/calibration"
for suite in libero_spatial libero_object libero_goal libero_10; do
    file="sacq_calibration_${suite}_20261029.tar.gz"
    curl -fL --retry 3 "https://github.com/haesunglee116/SACQ/releases/download/calibration-v1/$file" -o "$work/$file"
    tar -xzf "$work/$file" -C "$work/calibration"
done
```

**Reuse the 2-bit allocation.** This fits codebooks and scalar weights to your checkpoint, reassigns indices, calibrates codebooks and scales, and writes the loadable bundle to `--output/bundle`. Use a fresh output directory with space for intermediate weights and the exported checkpoint. Select 16 fitting requests per suite by their zero-based indices in the training split. The sample selection in the command is an example for your own run. Indices accept comma-separated integers and inclusive ranges.

```bash
python -m gr00t_libero.quantize \
    --workspace "$work/workspace" --processor "$work/inputs/processor" \
    --suite libero_spatial --model /path/to/your/libero-checkpoint \
    --data-root "$work/calibration" --fit-train-indices 0-15 \
    --output "$work/quantized"

python -m gr00t_libero.inference \
    --workspace "$work/workspace" --bundle "$work/quantized/bundle" \
    --request "$work/my-observation.msgpack" --output "$work/quantized-action"
```

Omit `--request` to run the example observation included in the exported bundle. Add `--prepare-only` to the quantization command to check local inputs and write fitting and scalar plans on CPU. Use another fresh output directory for the GPU run.

**Search for a new allocation.** Place one checkpoint in each of `$models/libero_spatial`, `$models/libero_object`, `$models/libero_goal`, and `$models/libero_10`. The four-suite search shares the Spatial language codebooks, fits action codebooks per suite and evaluates every candidate across all four suites. Select 10 additional training indices per suite for search. The driver refines and exports the suite you specify.

```bash
python -m gr00t_libero.quantize \
    --workspace "$work/workspace" --processor "$work/inputs/processor" \
    --suite libero_spatial --allocation search --models-root "$models" \
    --data-root "$work/calibration" --fit-train-indices 0-15 --search-train-indices 16-25 \
    --output "$work/searched"
```

**GPU selection.** Both modes use the visible NVIDIA GPUs on one host. Pass `--gpus 1` for serial execution or, for example, set `CUDA_VISIBLE_DEVICES=1,3,5` to use those three devices. Each worker loads a full policy during model-based stages, so one GPU must have enough memory for that stage. Calibration uses up to six GPUs for its global batch of six requests and keeps 1,152 optimizer steps. With fewer GPUs, workers process more requests per step. Different reduction orders can produce small floating-point differences.
