"""Fit and calibrate SACQ on a GR00T N1.7 Google Robot checkpoint."""
import argparse
import csv
import math
from pathlib import Path
import shutil
import sys

from gr00t_libero.quantize import (checkpoint_shapes, csv_rows, dispatch, download_processor,
                                  execute, read, ref, verify_workspace, visible_devices, write)
from gr00t_libero.inference_bundle import export
from .download_calibration import records

PRESETS = Path(__file__).with_name('presets')
VECTOR_SIZES = (2048, 1024, 512, 256, 128, 64, 32, 16)
SCALAR_BITS = {90000: 4, 80000: 3}


def write_allocation(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('layer', 'params', 'bit', 'k', 'scope'))
        writer.writeheader()
        writer.writerows(rows)


def vector_path(root, row):
    suffix = '__ck.pt' if row['scope'] == 'dit' else '.pt'
    return root / 'fits' / str(row['k']) / (row['layer'] + suffix)


def scalar_path(root, name, bits):
    return root / 'scalar' / str(bits) / (name + '.pt')


def prepare(args):
    root = args.output.resolve()
    rate = args.bits.replace('.', 'p')
    recipe = read(PRESETS / f'inference_simpler_google_w{rate}.json')
    processor = args.processor or download_processor(recipe)
    paths = {key: Path(value).resolve() for key, value in {
        'workspace': args.workspace, 'model': args.model, 'data': args.data_root,
        'processor': processor}.items()}
    for path in paths.values():
        if not path.is_dir() or root.is_relative_to(path) or path.is_relative_to(root):
            raise ValueError(f'Provide an existing input directory separate from the output: {path}')
    missing = [r['filename'] for r in recipe['upstream'] if r['kind'] == 'processor'
               and not (paths['processor'] / r['filename']).is_file()]
    if missing:
        raise ValueError(f'Missing Cosmos processor file: {missing[0]}')
    verify_workspace(paths['workspace'])
    splits = records(paths['data'])
    config = read(paths['model'] / 'config.json')
    embodiments = read(paths['model'] / 'embodiment_id.json')
    processor_config = read(paths['model'] / 'processor_config.json')['processor_kwargs']
    modalities = processor_config['modality_configs'].get('simpler_env_google', {})
    action = modalities.get('action', {})
    if (embodiments.get('simpler_env_google') != 0 or config.get('num_inference_timesteps') != 4
            or action.get('delta_indices') != list(range(8))
            or action.get('modality_keys') != ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']
            or len(action.get('action_configs', ())) != 7
            or any(c.get('rep') != 'ABSOLUTE' for c in action['action_configs'])):
        raise ValueError('Expected a GR00T N1.7 Google Robot checkpoint with its eight-step action configuration')
    rows = csv_rows(PRESETS / f'w{rate}.csv')
    shapes = checkpoint_shapes(paths['model'])
    for row in rows:
        if len(shapes.get(row['layer'], [])) != 2 or math.prod(shapes[row['layer']]) != int(row['params']):
            raise ValueError('Checkpoint does not match Google Robot preset: ' + row['layer'])
    names = {r['layer'] for r in rows}
    vision = [r['layer'] for r in recipe['inference']['workshop_model']['gptq'] if r['layer'] not in names]
    if len(names) != 338 or len(set(vision)) != 104 or not set(vision) <= shapes.keys():
        raise ValueError('Expected 338 language/action and 104 fixed vision projections')
    root.mkdir(parents=True, exist_ok=False)
    allocation = root / 'allocation.csv'
    if args.allocation == 'reuse':
        shutil.copyfile(PRESETS / f'w{rate}.csv', allocation)
    job = dict(**{k: str(v) for k, v in paths.items()}, root=str(root), bits=args.bits,
               allocation=args.allocation, rows=rows, vision=vision, seed=recipe['inference']['seed'],
               denoising_steps=recipe['inference']['denoising_steps'])
    write(root / 'job.json', job)
    return root, job, splits


def run(args):
    devices = None if args.prepare_only else visible_devices(args.gpus)
    root, job, splits = prepare(args)
    if args.prepare_only:
        print(f'Inputs verified at {root}')
        return
    base = [sys.executable, '-m', 'gr00t_simpler.worker', root / 'job.json']
    search = args.allocation == 'search'
    execute([*base, 'metrics'], devices[:1])
    fits = []
    for scope in ('vlm', 'dit'):
        for size in VECTOR_SIZES:
            layers = [r['layer'] for r in job['rows'] if r['scope'] == scope and (search or int(r['k']) == size)]
            if layers:
                listing = root / f'{scope}-{size}.txt'
                listing.write_text('\n'.join(layers) + '\n')
                fits.append([*base, scope, size, listing])
    dispatch(fits, devices)

    def shards(stage, names):
        commands = []
        for start in range(0, len(names), 16):
            path = root / f'{stage}-{start}.json'
            write(path, names[start:start + 16])
            commands.append([*base, stage, path])
        dispatch(commands, devices)

    scalar = [(name, [4]) for name in job['vision']]
    for row in job['rows']:
        k = int(row['k'])
        if search or k in SCALAR_BITS:
            scalar.append((row['layer'], [4, 3] if search else [SCALAR_BITS[k]]))
    shards('scalar', scalar)
    def distributed(stage, workers):
        execute([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node', len(workers),
                 '--module', 'gr00t_simpler.worker', root / 'job.json', stage], workers)

    if search:
        distributed('search', devices)
    rows = csv_rows(root / 'allocation.csv')
    shards('index', [r['layer'] for r in rows if int(r['k']) not in SCALAR_BITS])
    distributed('calibrate', devices[:8])
    gptq = [(name, 4) for name in job['vision']]
    gptq.extend((r['layer'], SCALAR_BITS[int(r['k'])]) for r in rows if int(r['k']) in SCALAR_BITS)
    model = {k: ref(root / f'{k}.pt') for k in ('vlm', 'dit')}
    model.update(gptq=[dict(layer=n, bits=b, **ref(scalar_path(root, n, b))) for n, b in gptq],
                 expected_gptq_count=len(gptq), expected_sacq_count=338 - len(gptq) + len(job['vision']))
    request = Path(job['data']) / splits['validation'][0]['file']
    export(dict(schema='sacq_inference_export_v1', suite='simpler_google', condition='sacq',
                model=job['model'], processor=job['processor'], seed=job['seed'], denoising_steps=job['denoising_steps'],
                request=ref(request), workshop_model=model), root / 'bundle')
    print(f'Inference bundle ready at {root / "bundle"}')


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ('workspace', 'model', 'data-root', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--processor', type=Path)
    p.add_argument('--bits', choices=('1.5', '2'), default='2')
    p.add_argument('--allocation', choices=('reuse', 'search'), default='reuse')
    p.add_argument('--gpus', type=int)
    p.add_argument('--prepare-only', action='store_true', help='Verify inputs and write the job on CPU')
    run(p.parse_args())


if __name__ == '__main__':
    main()
