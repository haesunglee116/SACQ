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
