"""Quantize a GR00T N1.7 LIBERO checkpoint and export an A16 inference bundle."""
import argparse
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from . import bank, inference_bundle, installation_specs, pipeline, prepare_scalar_bank, preset_stages
from .inference import custom_request
from .jobs import Builder
from .preset import PRESET
from .scalar_bank import BITS, ScalarBank

REPO = Path(__file__).resolve().parents[1]
PRESET_DATA = json.loads(PRESET.read_text())
SUITES = PRESET_DATA['suites']
TRAINER_DIR = 'libero_pro_eval/quantization_analysis/workshop_metricv2_calibration_20260919/source'
ROLES = 'libero_pro_eval/quantization_analysis/gr00t_dit_scalar_vs_vector_2026-07-17/dit_modules.csv'


def read(path):
    return json.loads(Path(path).read_text())


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def ref(path):
    return dict(path=str(path), sha256=pipeline.sha(path))


def write(path, value):
    pipeline.atomic(path, value)
    return path


def train_indices(text, count):
    """Accept zero-based train ordinals, with inclusive ranges."""
    result = []
    for item in text.split(','):
        first, sep, last = item.partition('-')
        if not first.isdecimal() or (sep and not last.isdecimal()):
            raise ValueError('Training indices must be integers or inclusive ranges')
        start, stop = int(first), int(last) if sep else int(first)
        if not 0 <= start <= stop < 576:
            raise ValueError('Training index outside 0..575')
        result.extend(range(start, stop + 1))
    if len(result) != count or len(set(result)) != count:
        raise ValueError(f'Select exactly {count} distinct training indices per suite')
    return result


def load_records(root, manifest, suite):
    records = manifest['suites'][suite]['records']
    result = []
    if (len(records) != 640 or len({r['sha256'] for r in records}) != 640
            or len({r['request_id'] for r in records}) != 640):
        raise ValueError(f'{suite} requires 640 distinct calibration requests')
    for i, record in enumerate(records):
        split = 'train' if i % 10 else 'validation'
        if record['position'] != i or record['split'] != split:
            raise ValueError(f'{suite} has an incompatible split at position {i}')
        path = pipeline.inside(root, record['file'])
        if path.suffix != '.msgpack' or pipeline.sha(path) != record['sha256']:
            raise ValueError(f'Calibration data differ from the manifest at {path}')
        result.append(dict(position=i, path=str(path), sha256=record['sha256']))
    return result


def select_requests(records, indices, directory):
    directory.mkdir(parents=True)
    for suite, rows in records.items():
        train = [r for r in rows if r['position'] % 10]
        for order, index in enumerate(indices):
            path = Path(train[index]['path'])
            (directory / f'{suite}_{order:04d}__{path.name}').symlink_to(path)
    return str(directory)


def visible_devices(count):
    import torch
    available = torch.cuda.device_count()
    if not 1 <= (available if count is None else count) <= available:
        raise ValueError(f'Requested {count or "CUDA"} GPUs, found {available} visible')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    ids = visible.split(',') if visible is not None else list(map(str, range(available)))
    return ids[:available if count is None else count]


def execute(command, devices):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(devices))
    subprocess.run(list(map(str, command)), cwd=REPO, env=env, check=True)


def dispatch(commands, devices):
    """One sequential queue per device. Each job sees its GPU as cuda:0."""
    def lane(index):
        for command in commands[index::len(devices)]:
            execute(command, [devices[index]])
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(lane, range(min(len(devices), len(commands)))))


def stage_commands(row, workspace):
    return [[sys.executable, workspace / c['entrypoint'], *c['argv']] for c in row['commands']]


def file_refs(root):
    return [ref(p) for p in sorted(root.rglob('*')) if p.is_file()
            and not {'.cache', '.git'}.intersection(p.relative_to(root).parts)]


def checkpoint_shapes(root):
    from safetensors import safe_open
    index = root / 'model.safetensors.index.json'
    shards = sorted(set(read(index)['weight_map'].values())) if index.exists() else ['model.safetensors']
    shapes = {}
    for shard in shards:
        with safe_open(str(root / shard), framework='pt', device='cpu') as data:
            for key in data.keys():
                if key.endswith('.weight'):
                    shapes[key[:-7]] = data.get_slice(key).get_shape()
    return shapes


def verify_workspace(workspace):
    receipt = read(workspace / 'SOURCE_RECEIPT.json')
    if receipt.get('gr00t_revision') != pipeline.GR00T_REVISION:
        raise ValueError('Prepare a workspace with the pinned GR00T checkout')
    staged = {r['file']: r['sha256'] for r in receipt['sources']}
    for name, expected in staged.items():
        if pipeline.sha(pipeline.inside(workspace, name)) != expected:
            raise ValueError('Changed staged source: ' + name)
    for row in read(pipeline.ROOT / 'SOURCE_MANIFEST.json'):
        source = (pipeline.ROOT / 'sources' / row['file']).read_text().replace('@WORKSPACE@', str(workspace))
        if hashlib.sha256(source.encode()).hexdigest() != staged.get(row['file']):
            raise ValueError('Prepare a new workspace from this SACQ checkout')
    for name, local in [('release_stage.py', 'stage.py'), ('release_bank.py', 'bank.py'),
                        ('release_scalar_bank.py', 'scalar_bank.py'),
                        (pipeline.F+'release_configuration.py', 'configuration.py'),
                        (pipeline.F+'release_cache_identity.py', 'cache_identity.py')]:
        if staged.get(name) != pipeline.sha(pipeline.ROOT / local):
            raise ValueError('Prepare a new workspace from this SACQ checkout')


def scalar_jobs(models, processor, workspace, trainer, records, rows, vision, args):
    commands, receipts = [], []
    processor_files = file_refs(processor)
    for suite, root in models.items():
        shapes = checkpoint_shapes(root)
        missing = [n for n in [*(r['layer'] for r in rows), *vision] if n not in shapes]
        if missing:
            raise ValueError(f'{suite} checkpoint is missing {missing[0]}')
        if any(len(shapes[r['layer']]) != 2 or math.prod(shapes[r['layer']]) != int(r['params']) for r in rows):
            raise ValueError(f'{suite} checkpoint dimensions differ from the GR00T N1.7 preset')
        common = dict(model=str(root), model_files=file_refs(root), suite=suite,
                      processor=str(processor), processor_files=processor_files,
                      trainer=trainer, workspace=str(workspace),
                      records=[r for r in records[suite] if r['position'] % 10])
        for bits in (3, 4):
            names = [(r['layer'], r['scope']) for r in rows if args.allocation == 'search'
                     or BITS.get(int(r['k'])) == bits]
            if bits == 4 and suite == args.suite:
                names.extend((name, 'vision') for name in vision)
            for start in range(0, len(names), 8):
                out = args.output / 'scalar' / suite / f'w{bits}-{start:03d}'
                targets = [dict(layer=n, scope=s, bits=bits, shape=shapes[n]) for n, s in names[start:start+8]]
                path = write(out/'job.json', dict(common, out=str(out), targets=targets))
                commands.append([sys.executable, '-m', 'gr00t_libero.prepare_scalar_bank', 'run', path])
                receipts.append(out/'COMPLETE.json')
    return commands, receipts


def refine(args, allocation, fitted, scalar, vision, records, model, trainer, devices):
    out, workspace = args.output, args.workspace
    rows = csv_rows(allocation)
    scalar_bank = ScalarBank(ref(scalar))
    background = [scalar_bank.entry(args.suite, name, bits)
                  for name, bits in [(n, 4) for n in vision] +
                  [(r['layer'], BITS[int(r['k'])]) for r in rows if int(r['k']) in BITS]]
    common = dict(schema='sacq_worker_build_v1', workspace=str(workspace), trainer=trainer,
                  allocation=ref(allocation), bank_manifest=ref(fitted),
                  bank_selection=dict(suite=args.suite, init='aware'), gptq=background)
    job = dict(suite=args.suite, processor=str(args.processor), model=str(model))
    index = Builder().build('index', dict(common, job=dict(job, out=str(out/'index'),
                  index_settings=PRESET_DATA['index_settings']),
                  records=[r for r in records if r['position'] % 10],
                  target_layers=[r['layer'] for r in rows if int(r['k']) not in BITS]))
    commands, shards = [], []
    for start in range(0, len(index['targets']), 8):
        target = out/'index'/str(start)
        path = write(target/'job.json', dict(index, out=str(target), targets=index['targets'][start:start+8]))
        commands.append([sys.executable, workspace/pipeline.ENTRYPOINTS['index'][0], path])
        shards.append((path, target/'COMPLETE.json'))
    dispatch(commands, devices)
    target = out/'calibrated'
    training = PRESET_DATA['training']
    calibration = Builder().build('calibration', dict(common,
        job=dict(job, out=str(target), local_output=str(target), local_qa=str(out/'cache'),
                 batch_cache=str(out/'batches'), tag='sacq2', training=training),
        cached_launcher=ref(workspace/TRAINER_DIR/'centroid_ft_cached_batches_launcher_2026_08_26.py'),
        all_records=records, index_shards=[dict(job=ref(p), completion=ref(c)) for p, c in shards]))
    path = write(out/'calibration-job.json', calibration)
    workers = devices[:training['global_batch']]
    prefix = [sys.executable]
    if len(workers) > 1:
        prefix.extend(['-m', 'torch.distributed.run', '--standalone', '--nproc-per-node', str(len(workers))])
    execute([*prefix, workspace/pipeline.ENTRYPOINTS['calibration'][0], path], workers)
    complete = read(target/'TRAINING_COMPLETE.json')
    if (complete['status'] != 'COMPLETE' or complete['job_sha256'] != pipeline.sha(path)
            or complete['updates'] != training['expected_updates']):
        raise ValueError('Calibration completion does not match this job')
    fixed = [r['module_name'] for r in csv_rows(workspace/ROLES) if 'vl_self_attention' in r['module_name']]
    if len(set(fixed)) != 24:
        raise ValueError('Expected 24 fixed action attention projections')
    templates = {}
    for scope, names in [('vlm', []), ('dit', fixed)]:
        template = out / f'{scope}-background.txt'
        template.write_text(''.join(f'{name}=4\n' for name in names))
        templates[scope] = ref(template)
    spec = write(out/'installation.json', dict(schema='sacq_installation_specs_v1',
                 calibration_job=ref(path), allocation=ref(allocation), templates=templates))
    specs = installation_specs.prepare(spec, out/'installation')['calibration']
    return dict(specs, vlm=complete['outputs']['vlm'], dit=complete['outputs']['dit'],
                gptq=background, expected_sacq_count=calibration['sacq_count'], expected_gptq_count=len(background))


def download_processor(recipe):
    from huggingface_hub import snapshot_download

    files = [row for row in recipe['upstream'] if row['kind'] == 'processor']
    (repo, revision), = {(r['repo_id'], r['revision']) for r in files}
    root = Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=[r['filename'] for r in files]))
    for row in files:
        if pipeline.sha(root / row['filename']) != recipe['inference']['files'][row['target']]:
            raise ValueError('Processor checksum mismatch: ' + row['filename'])
    return root


def run(args):
    search = args.allocation == 'search'
    if search != bool(args.models_root) or search != bool(args.search_train_indices):
        raise ValueError('Use --models-root and --search-train-indices together for a fresh search')
    fit = train_indices(args.fit_train_indices, 16)
    search_indices = train_indices(args.search_train_indices, 10) if search else []
    if set(fit).intersection(search_indices):
        raise ValueError('Select distinct fitting and search requests')
    if args.gpus is not None and args.gpus < 1:
        raise ValueError('--gpus must be positive')
    devices = None if args.prepare_only else visible_devices(args.gpus)
    models = {s: args.models_root/s for s in SUITES} if search else {args.suite: args.model}
    verify_workspace(args.workspace)
    if sys.flags.optimize or any(k in os.environ for k in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK')):
        raise ValueError('Launch the driver once using unoptimized Python, outside torchrun')
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f'Choose a fresh output directory: {args.output}')
    directories = [args.workspace, args.data_root, *models.values()]
    if args.processor is not None:
        directories.append(args.processor)
    for root in directories:
        if not root.is_dir() or args.output.is_relative_to(root):
            raise ValueError(f'Provide an existing input directory separate from the output: {root}')
    spatial_recipe = read(PRESET.parent/'inference_spatial_w1p5a16.json')
    if args.processor is None:
        args.processor = download_processor(spatial_recipe)
        if args.output.is_relative_to(args.processor):
            raise ValueError('Choose an output directory outside the Cosmos snapshot')
    manifest = read(args.calibration_manifest)
    records = {s: load_records(args.data_root, manifest, s) for s in SUITES}
    request = args.request or Path(records[args.suite][0]['path'])
    _, request_digest = custom_request(request)
    args.output.mkdir(parents=True, exist_ok=False)
    base = dict(workspace=str(args.workspace), processor=str(args.processor),
                models={s: str(p) for s, p in models.items()}, output_root=str(args.output))
    fit_dir = select_requests(records, fit, args.output/'fitting-requests')
    fitting = preset_stages.prepare('fitting', dict(base, vlm_requests=fit_dir, dit_requests=fit_dir),
                                    args.output/'fitting-plan', suite=None if search else args.suite)
    if search:
        search_dir = select_requests(records, search_indices, args.output/'search-requests')
    recipe = spatial_recipe['inference']
    vision = [r['layer'] for r in recipe['workshop_model']['gptq'] if r['layer'].startswith('backbone.model.model.visual.')]
    if len(set(vision)) != 104:
        raise ValueError('Expected 104 fixed vision targets')
    trainer = ref(args.workspace/TRAINER_DIR/'train_centroid_ft_2026_08_05.py')
    allocation = PRESET.parent/PRESET_DATA['allocation']['file']
    scalar_commands, receipts = scalar_jobs(models, args.processor, args.workspace, trainer, records,
                                            csv_rows(allocation), vision, args)
    write(args.output/'plan.json', dict(suite=args.suite, allocation=args.allocation,
          calibration_manifest=ref(args.calibration_manifest), fitting_indices=fit, search_indices=search_indices,
          fitting_commands=len(fitting['commands']), scalar_jobs=len(receipts), global_batch=PRESET_DATA['training']['global_batch']))
    if args.prepare_only:
        print(f'Prepared {args.output}/plan.json')
        return
    commands = stage_commands(fitting, args.workspace)
    metrics_count = len(models)
    dispatch(commands[:metrics_count], devices)
    dispatch(commands[metrics_count:], devices)
    fitted = write(args.output/'fitted.json', bank.build_inventory(read(args.output/'fitting-plan/inventory-spec.json')))
    dispatch(scalar_commands, devices)
    scalar = args.output/'scalar.json'
    prepare_scalar_bank.merge(receipts, scalar)
    if search:
        row = preset_stages.prepare('allocation', dict(base, bank_manifest=str(fitted), scalar_bank_manifest=str(scalar),
                                    allocation_requests=search_dir), args.output/'allocation-plan', gpus=len(devices))
        execute(stage_commands(row, args.workspace)[0], devices)
        allocation = args.output/'allocation_ckpt2.00.csv'
    overlay = refine(args, allocation, fitted, scalar, vision, records[args.suite], models[args.suite], trainer, devices)
    inference_bundle.export(dict(schema='sacq_inference_export_v1', condition='sacq', suite=args.suite,
              model=str(models[args.suite]), processor=str(args.processor), request=dict(path=str(request), sha256=request_digest),
              seed=recipe['seed'], denoising_steps=recipe['denoising_steps'], workshop_model=overlay), args.output/'bundle')
    print(f'Exported {args.output}/bundle/inference.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('workspace', 'data-root', 'output'):
        p.add_argument('--'+name, required=True, type=lambda v: Path(v).resolve())
    p.add_argument('--processor', type=lambda v: Path(v).resolve(), help='Local Cosmos processor (default: pinned Hugging Face snapshot)')
    p.add_argument('--suite', choices=SUITES, required=True)
    models = p.add_mutually_exclusive_group(required=True)
    models.add_argument('--model', type=lambda v: Path(v).resolve(), help='LIBERO BF16 checkpoint for allocation reuse')
    models.add_argument('--models-root', type=lambda v: Path(v).resolve(), help='Four suite-named BF16 directories for search')
    p.add_argument('--allocation', choices=('reuse', 'search'), default='reuse')
    p.add_argument('--fit-train-indices', required=True, help='16 zero-based training indices per suite, e.g. inclusive ranges')
    p.add_argument('--search-train-indices', help='10 additional training indices per suite for allocation search')
    p.add_argument('--calibration-manifest', type=lambda v: Path(v).resolve(), default=REPO/'data/libero_calibration/manifest.json')
    p.add_argument('--request', type=lambda v: Path(v).resolve(), help='Example observation to include in the bundle')
    p.add_argument('--gpus', type=int, help='Use the first N visible GPUs on this host (default: all)')
    p.add_argument('--prepare-only', action='store_true', help='Verify inputs and prepare fitting and scalar jobs on CPU')
    args = p.parse_args()
    try:
        run(args)
    except (ValueError, OSError) as error:
        p.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
