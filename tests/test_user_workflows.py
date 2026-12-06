import argparse
import ast
import csv
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from gr00t_libero import inference, quantize as q


class WorkflowTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires PyTorch')
    def test_visible_device_subset_and_dispatch(self):
        for n in (1, 2, 3, 4, 5, 6, 8):
            with self.subTest(n=n), patch.dict('os.environ', CUDA_VISIBLE_DEVICES='7,2,0,1,3,4,5,6'), \
                    patch('torch.cuda.device_count', return_value=8), patch.object(q, 'execute') as execute:
                devices = q.visible_devices(n)
                q.dispatch(list(range(23)), devices)
                actual = {c.args[0]: c.args[1] for c in execute.call_args_list}
                self.assertEqual(actual, {i: [devices[i % n]] for i in range(23)})
                self.assertEqual(len(execute.call_args_list), 23)

    def test_allocation_round_covers_every_layer_in_every_suite(self):
        source = next((q.pipeline.ROOT/'sources').rglob('coord_descent_final_multisuite_*.py'))
        tree = ast.parse(source.read_text())
        nodes = [n for n in tree.body if getattr(n, 'name', '') in ('MultiSuitePool', 'atomic_json')]
        ns = dict(Path=Path, tempfile=tempfile, subprocess=Mock(), sys=sys, __file__=str(source), json=json,
                  SUITES=q.SUITES, csv=csv, math=math, LADDER=[16, 8], BIT_OF_K={16: 1., 8: .75})
        exec(compile(ast.Module(nodes, []), str(source), 'exec'), ns)
        candidates = list('abcdefghij')
        with tempfile.TemporaryDirectory() as tmp:
            for n in (1, 3, 4, 5, 6, 8):
                with self.subTest(n=n):
                    args = argparse.Namespace(n_gpus=n, workers_per_suite=math.ceil(n/4), requests_per_suite=10)
                    pool = ns['MultiSuitePool'](args, candidates, Path(tmp))
                    self.assertEqual(len(pool.procs), n)
                    jobs = []
                    for i in range(n):
                        for suite, group in q.read(pool.work_dir/f'device_{i}.json'):
                            jobs.append((suite, group))
                            shard = (pool.work_dir/f'shard_{group}.txt').read_text().splitlines()
                            q.write(pool.work_dir/f'round_0_result_{suite}_shard{group}.json',
                                    dict(suite=suite, shard_group=group, base_err=1., deltas={k: .25 for k in shard}))
                    self.assertCountEqual(jobs, pool.jobs)
                    _, deltas, _ = pool.measure(dict.fromkeys(candidates, 16), .75)
                    self.assertEqual(deltas, dict.fromkeys(candidates, .25))
                    pool.shutdown()

    def test_indices_and_single_model_plan(self):
        self.assertEqual(q.train_indices('10-12,0', 4), [10, 11, 12, 0])
        for text in ('10,10', '575-576', '0-3', '-1'):
            with self.assertRaises(ValueError):
                q.train_indices(text, 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            requests = root/'fit'
            requests.mkdir()
            for i in range(64):
                (requests/f'{i}.msgpack').touch()
            suite = 'libero_object'
            bindings = dict(workspace=str(root), processor=str(root), models={suite: str(root/'model')},
                            output_root=str(root/'build'), vlm_requests=str(requests), dit_requests=str(requests))
            out = root/'plan'
            q.preset_stages.prepare('fitting', bindings, out, suite=suite)
            groups = q.read(out/'inventory-spec.json')['groups']
            actual = [(n, g['k']) for g in groups for n in g['layers']]
            expected = [(r['layer'], int(r['k'])) for r in q.csv_rows(q.PRESET.parent/'sacq2_allocation.csv')
                        if int(r['k']) not in q.BITS]
            self.assertCountEqual(actual, expected)
            self.assertTrue(all(q.read(p)['checkpoint'] == str(root/'model') for p in out.glob('vlm_*.json')))

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ('numpy', 'msgpack', 'PIL')), 'policy request dependencies')
    def test_custom_observation_round_trip(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root/'camera.png'
            Image.new('RGB', (256, 256), (1, 2, 3)).save(image)
            path = root/'observation.msgpack'
            command = [sys.executable, '-m', 'gr00t_libero.request_io', '--image', str(image), '--wrist-image', str(image),
                       '--pose', '1', '2', '3', '0', '0', '0', '--gripper', '0', '1', '--instruction', 'pick', '--output', str(path)]
            subprocess.run(command, check=True, cwd=q.REPO)
            payload, digest = inference.custom_request(path)
            obs = payload['observation']
            self.assertEqual(digest, q.pipeline.sha(path))
            self.assertEqual(obs['state.gripper'].tolist(), [[[0., 1.]]])
            self.assertEqual(obs['video.image'][0, 0, 0, 0].tolist(), [1, 2, 3])

    def test_refinement_export_with_completed_worker_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root/'workspace'
            q.pipeline.prepare(workspace)
            runtime = workspace/'libero_pro_eval/Isaac-GR00T-N1.7/gr00t/policy/gr00t_policy.py'
            runtime.parent.mkdir(parents=True, exist_ok=True)
            runtime.write_text('# policy fixture')
            receipt = q.read(workspace/'SOURCE_RECEIPT.json')
            receipt['sources'].append(dict(file=str(runtime.relative_to(workspace)), sha256=q.pipeline.sha(runtime)))
            q.write(workspace/'SOURCE_RECEIPT.json', receipt)
            suite = 'libero_spatial'
            args = argparse.Namespace(workspace=workspace, processor=root/'processor', suite=suite, output=root/'out')
            args.processor.mkdir()
            model = root/'model'
            model.mkdir()
            sample = root/'input.msgpack'
            sample.write_bytes(b'fixture')
            for folder in (model, args.processor):
                (folder/'config.json').write_text('{}')
            records = [dict(q.ref(sample), position=i) for i in range(640)]
            trained = dict(layer='language', scope='vlm', k=16, suite='shared', init='aware', **q.ref(sample))
            fitted = q.write(root/'fitted.json', dict(schema='sacq_packed_bank_v1', artifacts=[trained]))
            bg = [dict(layer=n, suite=suite, bits=4, method='GPTQ', **q.ref(sample)) for n in ('fixed', 'vision')]
            scalar = q.write(root/'scalar.json', dict(schema='sacq_gptq_scalar_bank_v1', artifacts=bg))
            alloc = root/'alloc.csv'
            alloc.write_text('layer,scope,k\nlanguage,vlm,16\nfixed,dit,90000\n')

            def index(commands, devices):
                for command in commands:
                    path = command[-1]
                    job = q.read(path)
                    self.assertEqual(len(job['records']), 576)
                    outputs = [dict(r, indices_only_verified=True, job_sha256=q.pipeline.sha(path)) for r in job['targets']]
                    q.write(Path(job['out'])/'COMPLETE.json', dict(status='COMPLETE', job_sha256=q.pipeline.sha(path), outputs=outputs))

            def calibrate(command, devices):
                self.assertEqual(len(devices), 6)
                self.assertIn('torch.distributed.run', command)
                job = q.read(command[-1])
                self.assertEqual(len(job['all_records']), 640)
                q.write(Path(job['local_output'])/'TRAINING_COMPLETE.json', dict(status='COMPLETE',
                        updates=1152, outputs={'vlm': q.ref(sample), 'dit': q.ref(sample)}, job_sha256=q.pipeline.sha(command[-1])))

            trainer = q.ref(workspace/q.TRAINER_DIR/'train_centroid_ft_2026_08_05.py')
            with patch.object(q, 'dispatch', index), patch.object(q, 'execute', calibrate):
                overlay = q.refine(args, alloc, fitted, scalar, ['vision'], records, model, trainer, list('01234567'))
            bundle = root/'bundle'
            q.inference_bundle.export(dict(schema='sacq_inference_export_v1', condition='sacq',
                suite=suite, seed=7000, denoising_steps=4, request=q.ref(sample), processor=str(args.processor),
                model=str(model), workshop_model=overlay), bundle)
            _, plan = inference.preflight(bundle, workspace)
            self.assertEqual(plan['workshop_model']['expected_gptq_count'], 2)

    def test_prepare_both_modes_without_cuda(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            requests = root/'records.msgpack'
            requests.write_bytes(b'fixture')
            records = [dict(q.ref(requests), position=i) for i in range(640)]
            manifest = q.write(root/'manifest.json', {})
            rows = q.csv_rows(q.PRESET.parent/'sacq2_allocation.csv')
            shapes = {r['layer']: [int(r['params']), 1] for r in rows}
            recipe = q.read(q.PRESET.parent/'inference_spatial_w1p5a16.json')
            for r in recipe['inference']['workshop_model']['gptq']:
                shapes.setdefault(r['layer'], [1, 1])
            for name in ('processor', 'data', 'workspace', *q.SUITES):
                (root/name).mkdir()
            trainer = root/'workspace'/q.TRAINER_DIR/'train_centroid_ft_2026_08_05.py'
            trainer.parent.mkdir(parents=True)
            trainer.touch()
            # Keep the checkpoints outside the output tree in both modes.
            model_root = root/'models'
            model_root.mkdir()
            for suite in q.SUITES:
                (root/suite).rename(model_root/suite)
            for mode, count in [('reuse', 111), ('search', 338*2*4+104)]:
                args = argparse.Namespace(suite=q.SUITES[0], allocation=mode, output=root/mode, workspace=root/'workspace',
                    processor=root/'processor', data_root=root/'data', model=model_root/q.SUITES[0],
                    models_root=model_root if mode=='search' else None, search_train_indices='16-25' if mode=='search' else None,
                    fit_train_indices='0-15', request=None, prepare_only=True, gpus=None, calibration_manifest=manifest)
                with patch.object(q, 'verify_workspace'), patch.object(q, 'load_records', return_value=records), \
                        patch.object(q, 'checkpoint_shapes', return_value=shapes), \
                        patch.object(q, 'custom_request', return_value=({}, q.pipeline.sha(requests))), \
                        patch.object(q, 'visible_devices', side_effect=AssertionError('GPU used')):
                    q.run(args)
                self.assertEqual(len(list((args.output/'fitting-requests').glob('*.msgpack'))), 64)
                self.assertEqual(len(list((args.output/'search-requests').glob('*.msgpack'))), 40 if mode=='search' else 0)
                jobs = [q.read(p) for p in (args.output/'scalar').rglob('job.json')]
                self.assertEqual(sum(len(j['targets']) for j in jobs), count)
                self.assertTrue(all(len(j['records'])==576 for j in jobs))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires PyTorch')
    def test_calibration_sums_uneven_rank_contributions(self):
        import torch
        trainer = next((q.pipeline.ROOT/'sources').rglob('train_centroid_ft_2026_08_05.py'))
        tree = ast.parse(trainer.read_text())
        sync = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name=='sync_gradients')
        partition = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign) and
                         isinstance(n.targets[0], ast.Name) and n.targets[0].id=='local_chunk')
        for world in (1, 2, 3, 4, 5, 6):
            chunk = list(range(1, 7))
            contributions = []
            for rank in range(world):
                ns = dict(world=world, rank=rank, ddp=world>1, chunk=chunk)
                exec(compile(ast.Module([partition], []), str(trainer), 'exec'), ns)
                contributions.append(ns['local_chunk'])
            self.assertCountEqual([i for rows in contributions for i in rows], chunk)
            for local in contributions:
                weight = torch.nn.Parameter(torch.zeros(1))
                weight.grad = torch.tensor([float(sum(local))])
                dist = Mock()
                dist.all_reduce.side_effect = lambda value: value.add_(sum(chunk)-sum(local))
                ns = dict(train_params=[weight], ddp=world>1, torch=torch, dist=dist)
                exec(compile(ast.Module([sync], []), str(trainer), 'exec'), ns)
                ns['sync_gradients'](len(chunk))
                self.assertEqual(weight.grad.item(), sum(chunk)/len(chunk))

    def test_calibration_download_verifies_before_installing(self):
        import hashlib
        import io
        import tarfile
        from gr00t_libero.download_calibration import fetch

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            name = 'suite/requests/input.msgpack'
            source = root/'release.tar.gz'
            with tarfile.open(source, 'w:gz') as archive:
                member = tarfile.TarInfo(name)
                member.size = 3
                archive.addfile(member, io.BytesIO(b'abc'))
            suite = dict(suite='suite', url=source.as_uri(), sha256=q.pipeline.sha(source))
            record = dict(file=name, size=3, sha256=hashlib.sha256(b'abc').hexdigest())
            manifest = dict(suites={'suite': dict(records=[record])})
            out = root/'data'
            with self.assertRaisesRegex(ValueError, 'archive checksum'):
                fetch(out, [dict(suite, sha256='wrong')], manifest)
            self.assertFalse((out/'suite').exists())
            fetch(out, [suite], manifest)
            with patch('subprocess.run', side_effect=AssertionError('duplicate download')):
                fetch(out, [suite], manifest)
            (out/name).write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                fetch(out, [suite], manifest)
            self.assertEqual((out/name).read_bytes(), b'bad')

    def test_processor_download_uses_only_pinned_files(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'processor.json').write_text('{}')
            hub = SimpleNamespace(snapshot_download=Mock(return_value=str(root)))
            recipe = dict(upstream=[dict(kind='processor', repo_id='cosmos', revision='pinned', filename='processor.json',
                                         target='processor/processor.json')],
                          inference=dict(files={'processor/processor.json': q.pipeline.sha(root/'processor.json')}))
            with patch.dict(sys.modules, huggingface_hub=hub):
                self.assertEqual(q.download_processor(recipe), root)
                hub.snapshot_download.assert_called_once_with(repo_id='cosmos', revision='pinned', allow_patterns=['processor.json'])
                (root/'processor.json').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    q.download_processor(recipe)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires PyTorch')
    def test_load_once_predict_twice_and_restore_loader(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        import numpy as np
        import torch
        from sacq import gr00t

        class Processor:
            @classmethod
            def from_pretrained(cls, name, **kwargs):
                return name

        class Model:
            def __init__(self):
                self.model = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
                self.model.action_head = SimpleNamespace(num_inference_timesteps=4)

        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            model = Mock(side_effect=lambda *a, **kw: Model())
            install = Mock(return_value={})
            actions = Mock(side_effect=[({'action.x': [1.]}, {}), ({'action.x': [2.]}, {})])
            wrapper = Mock(return_value=SimpleNamespace(get_action=actions))
            transformers = SimpleNamespace(AutoProcessor=Processor, Qwen3VLProcessor=type('Q', (Processor,), {}),
                                           Qwen3VLForConditionalGeneration=type('V', (Processor,), {}))
            hub = SimpleNamespace(constants=SimpleNamespace(HF_HUB_OFFLINE=False))
            modules = {'transformers': transformers, 'huggingface_hub': hub,
                       'gr00t.eval': SimpleNamespace(cosmos_quant_shim=SimpleNamespace()),
                       'gr00t.policy.gr00t_policy': SimpleNamespace(Gr00tPolicy=model, Gr00tSimPolicyWrapper=wrapper),
                       'gr00t.data.embodiment_tags': SimpleNamespace(EmbodimentTag=SimpleNamespace(LIBERO_PANDA='panda')),
                       'model_install': SimpleNamespace(install=install)}
            cfg = dict(model='model', processor='processor', condition='sacq', denoising_steps=4, suite='libero_spatial', seed=7000)
            original = Processor.__dict__['from_pretrained']
            with patch.dict(sys.modules, modules), patch.object(gr00t, 'preflight', return_value=(cfg, {})) as check, \
                    patch.object(torch.cuda, 'is_available', return_value=True), patch.object(torch.cuda, 'device', return_value=nullcontext()), \
                    patch.object(gr00t, '_seeded', return_value=nullcontext()):
                policy = gr00t.load_policy(workspace/'bundle', workspace=workspace)
                for value in (1., 2.):
                    output = policy.get_action({'observation': value})
                    np.testing.assert_array_equal(output['action.x'], [value])
                check.assert_called_once()
                install.assert_called_once()
                model.assert_called_once()
                self.assertEqual(actions.call_count, 2)
                self.assertIs(Processor.__dict__['from_pretrained'], original)
                self.assertFalse(hub.constants.HF_HUB_OFFLINE)
