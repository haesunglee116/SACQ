import json
from pathlib import Path
import unittest

import msgpack
import numpy as np
from sacq.gr00t import read_request


class GoogleObservationTests(unittest.TestCase):
    def test_saved_google_observation(self):
        def encode(array):
            return {b'nd': True, b'type': array.dtype.str, b'kind': 0,
                    b'shape': array.shape, b'data': array.tobytes()}

        obs = {'annotation.human.action.task_description': ['pick coke can'],
               'video.image': encode(np.zeros((1, 1, 256, 320, 3), dtype=np.uint8))}
        for name in ('x', 'y', 'z', 'rx', 'ry', 'rz', 'rw', 'gripper'):
            obs['state.' + name] = encode(np.ones((1, 1, 1), dtype=np.float32))
        raw = msgpack.packb({'request_id': 'google', 'observation': obs}, use_bin_type=True)
        decoded = read_request(raw, suite='simpler_google')
        self.assertEqual(decoded['observation']['state.rw'].item(), 1.0)
        with self.assertRaises(ValueError):
            read_request(raw, suite='libero_spatial')

    def test_weight_presets_bind_all_442_layers(self):
        presets = Path(__file__).resolve().parents[1] / 'gr00t_simpler/presets'
        for bits, count in [('w1p5', 337), ('w2', 335)]:
            manifest = json.loads((presets / f'inference_simpler_google_{bits}.json').read_text())
            cfg = manifest['inference']
            model = cfg['workshop_model']
            self.assertEqual(model['expected_sacq_count'], count)
            self.assertEqual(len({r['layer'] for r in model['gptq']}), 442 - count)
            for ref in [model['vlm'], model['dit'], *model['gptq']]:
                self.assertEqual(manifest['archive_files'][ref['path']], ref['sha256'])

    def test_create_google_request_from_measured_pose(self):
        import tempfile
        from PIL import Image
        from gr00t_simpler.request_io import create

        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / 'camera.png'
            Image.new('RGB', (320, 256), (17, 23, 41)).save(image)
            dest = Path(directory) / 'request.msgpack'
            args = (image, (0.1, 0.2, 0.3), (0., 0., 1., 0.), 0.75, 'Pick up the can', dest)
            create(*args)
            obs = read_request(dest.read_bytes(), suite='simpler_google')['observation']
            self.assertEqual(obs['state.rz'].item(), 1.)
            self.assertEqual(obs['state.rw'].item(), 0.)
            self.assertEqual(obs['state.gripper'].item(), .75)
            np.testing.assert_array_equal(obs['video.image'][0, 0, 0, 0], [17, 23, 41])
            with self.assertRaises(FileExistsError):
                create(*args)
            Image.new('RGB', (256, 320)).save(image)
            with self.assertRaisesRegex(ValueError, 'video.image'):
                create(*args[:-1], Path(directory) / 'bad.msgpack')

    def test_allocation_presets_match_scalar_installation(self):
        from gr00t_simpler.quantize import PRESETS, SCALAR_BITS, VECTOR_SIZES, csv_rows

        for rate in ('w1p5', 'w2'):
            rows = csv_rows(PRESETS / (rate + '.csv'))
            cfg = json.loads((PRESETS / f'inference_simpler_google_{rate}.json').read_text())['inference']
            frozen = {r['layer']: r['bits'] for r in cfg['workshop_model']['gptq']}
            names = {r['layer'] for r in rows}
            self.assertEqual(len(rows), len(names))
            self.assertEqual(len(names), 338)
            self.assertEqual(len(frozen.keys() - names), 104)
            for row in rows:
                k = int(row['k'])
                if k in SCALAR_BITS:
                    self.assertEqual(frozen[row['layer']], SCALAR_BITS[k])
                else:
                    self.assertIn(k, VECTOR_SIZES)
                    self.assertNotIn(row['layer'], frozen)

    def test_repeat_download_checks_existing_observations(self):
        import tempfile
        from unittest.mock import patch
        from gr00t_simpler import download_calibration as data
        from sacq.gr00t import sha

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'calibration'
            (root / 'requests').mkdir(parents=True)
            sample = root / 'requests/example.msgpack'
            sample.write_bytes(b'example')
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'splits': {'train': [
                {'file': 'requests/example.msgpack', 'sha256': sha(sample)}]}}))
            with patch.object(data, 'MANIFEST_SHA', sha(manifest)), patch.object(data.subprocess, 'run') as curl:
                data.download(root)
                sample.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'request checksum'):
                    data.download(root)
                curl.assert_not_called()

    def test_quantized_google_bundle_can_be_opened(self):
        import tempfile
        from gr00t_libero.inference_bundle import export
        from gr00t_libero.quantize import ref
        from sacq.gr00t import preflight, sha

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('model', 'processor'):
                (root / name).mkdir()
                (root / name / 'config.json').write_text('{}')
            for name in ('vlm.pt', 'dit.pt', 'scalar.pt', 'request.msgpack'):
                (root / name).write_bytes(name.encode())
            weights = {name: ref(root / (name + '.pt')) for name in ('vlm', 'dit')}
            weights.update(gptq=[dict(layer='projection', bits=4, **ref(root / 'scalar.pt'))],
                           expected_sacq_count=2, expected_gptq_count=1)
            bundle = root / 'bundle'
            export(dict(schema='sacq_inference_export_v1', condition='sacq', suite='simpler_google',
                        seed=0, denoising_steps=4, model=root / 'model', processor=root / 'processor',
                        request=ref(root / 'request.msgpack'), workshop_model=weights), bundle)
            workspace = root / 'workspace'
            source = workspace / 'libero_pro_eval/Isaac-GR00T-N1.7/gr00t/policy/gr00t_policy.py'
            source.parent.mkdir(parents=True)
            source.touch()
            (workspace / 'SOURCE_RECEIPT.json').write_text(json.dumps({'sources': [
                dict(file=str(source.relative_to(workspace)), sha256=sha(source))]}))
            _, plan = preflight(bundle, workspace)
            model = plan['workshop_model']
            self.assertEqual(Path(model['dit']['path']).read_bytes(), b'dit.pt')
            self.assertEqual(Path(model['gptq'][0]['path']).read_bytes(), b'scalar.pt')
