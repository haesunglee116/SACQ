import json
from pathlib import Path
import unittest
from unittest.mock import patch

from sacq import gr00t_a8
import torch


class PolicyPrecisionTests(unittest.TestCase):
    def test_bundles_share_projection_scope_and_have_suite_observations(self):
        presets = Path(__file__).resolve().parents[1] / 'gr00t_libero/presets'
        names = {'spatial': 'libero_spatial', 'object': 'libero_object',
                 'goal': 'libero_goal', 'long': 'libero_10'}
        examples = set()
        for label, suite in names.items():
            path, = presets.glob(f'inference_{label}_*.json')
            manifest = json.loads(path.read_text())
            cfg = manifest['inference']
            self.assertEqual(cfg['suite'], suite)
            self.assertTrue(all(row['filename'].startswith(suite + '/') for row in
                                manifest['upstream'] if row['kind'] == 'model'))
            self.assertEqual(cfg['workshop_model']['expected_sacq_count'], 337)
            self.assertEqual(cfg['workshop_model']['expected_gptq_count'], 105)
            request = cfg['request']
            digest = manifest['archive_files'][request]
            self.assertEqual(cfg['files'][request], digest)
            examples.add(digest)
        self.assertEqual(len(examples), 4)

    def test_int8_projection_with_bias_partial_tile_and_zero_row(self):
        torch.manual_seed(0)
        layer = torch.nn.Linear(32, 32, dtype=torch.bfloat16).eval()
        with torch.no_grad():
            layer.weight[1].zero_()
            x = torch.randn(3, 2, 32, dtype=torch.bfloat16)
            x[0, 1].zero_()
            layer.register_buffer('sacq_weight_scale', gr00t_a8._row_scale(layer.weight))
            with patch.object(torch, '_int_mm', wraps=torch._int_mm) as gemm:
                output = gr00t_a8._linear(layer, x)
            matrix = gemm.call_args.args[0]
            self.assertGreater(matrix.shape[0], 16)
            self.assertEqual(matrix.shape[0] % 16, 0)
            def rows(t):
                maximum = t.float().abs().amax(-1, keepdim=True)
                scale = torch.where(maximum == 0, 1.0, maximum / 127)
                return (t.float() / scale).round().clamp(-127, 127), scale
            activation, sa = rows(x.reshape(-1, 32))
            weight, sw = rows(layer.weight)
            expected = torch.addcmul(layer.bias.float(), (activation @ weight.T) * sw.T, sa)
            self.assertTrue(torch.equal(output, expected.reshape_as(output).bfloat16()))
