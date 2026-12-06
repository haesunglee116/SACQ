"""Calibrate Google Robot codebooks and scales against BF16 actions."""
import math
import random

import torch
import torch.distributed as dist

from sacq import calibration_layers
from sacq.index_correction import atomic_save
from .quantize import csv_rows


def calibrate(rt):
    from quantized_modules import replace_module

    rank, world = dist.get_rank(), dist.get_world_size()
    torch.backends.cuda.matmul.allow_tf32 = True
    core = rt.policy()
    train = rt.batches(core, 'train')
    val = rt.batches(core, 'validation')
    batches = train + val
    order_rng = random.Random(1)
    with torch.no_grad():
        refs = [rt.action(core, batch, 7000 + i)[..., :8, :].float().cpu() for i, batch in enumerate(batches)]
    rows = csv_rows(rt.root / 'allocation.csv')
    weights = rt.install(core, rows, corrected=True)
    trainables = {}
    calibration_layers.FP32_CODEBOOK_GRAD = True
    for name, packed in weights.items():
        layer = calibration_layers.QuantLinear(packed, core.model.get_submodule(name).bias, rt.device)
        replace_module(core.model, name, layer)
        trainables[name] = layer
    books = [m.codebook for m in trainables.values()]
    scales = [m.scales for m in trainables.values()]
    params = books + scales
    optimizer = torch.optim.AdamW([dict(params=books, lr=5e-5), dict(params=scales, lr=5e-6)], weight_decay=0)

    def predict(i):
        for layer in trainables.values():
            layer._wc = None
        pred = rt.action(core, batches[i], 7000 + i)[..., :8, :].float()
        reference = refs[i].to(rt.device)
        if pred.shape != reference.shape or not torch.isfinite(pred).all():
            raise ValueError('Invalid decoded action during calibration')
        return pred, reference

    @torch.no_grad()
    def validation():
        total = torch.zeros((), device=rt.device, dtype=torch.float64)
        for i in range(len(train) + rank, len(batches), world):
            pred, reference = predict(i)
            total += (pred - reference).norm() / reference.norm().clamp_min(1e-9)
        dist.all_reduce(total)
        return total.item() / len(val)

    def save():
        if rank != 0:
            return
        for scope in ('vlm', 'dit'):
            output = {}
            for row in rows:
                name = row['layer']
                if row['scope'] != scope or name not in weights:
                    continue
                p = dict(weights[name])
                layer = trainables[name]
                p['codebook'] = layer.codebook.detach().to(device='cpu', dtype=torch.bfloat16)
                p['scales'] = layer.scales.detach().to(device='cpu', dtype=torch.bfloat16)
                indices = p.pop('indices')
                bits = (len(p['codebook']) - 1).bit_length()
                p.update(index_shape=list(indices.shape), index_bits=bits,
                         packed_indices=calibration_layers.pack_indices(indices, bits))
                output[name] = p
            atomic_save(output, rt.root / (scope + '.pt'))

    best = validation()
    if not math.isfinite(best):
        raise ValueError('Nonfinite initial validation error')
    save()
    step = 0
    for epoch in range(12):
        order = list(range(len(train)))
        order_rng.shuffle(order)
        for offset in range(0, len(order), 8):
            optimizer.zero_grad(set_to_none=True)
            for i in order[offset:offset + 8][rank::world]:
                pred, reference = predict(i)
                (pred - reference).square().mean().backward()
            grads = []
            for p in params:
                if p.grad is None:
                    raise ValueError('Missing codebook or scale gradient')
                grads.append(p.grad)
            flat = torch._utils._flatten_dense_tensors(grads)
            dist.all_reduce(flat)
            flat.div_(8)
            for grad, synced in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                grad.copy_(synced)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step % 20 == 0 or step == 12 * len(train) // 8:
                score = validation()
                if not math.isfinite(score):
                    raise ValueError('Nonfinite validation error')
                if score < best:
                    best = score
                    save()
