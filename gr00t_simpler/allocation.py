"""Evaluate adjacent precision changes on the decoded Google Robot action."""
import math
import torch
import torch.distributed as dist

from sacq.index_correction import decode_fixed
from .quantize import SCALAR_BITS, VECTOR_SIZES, scalar_path, vector_path, write_allocation


@torch.no_grad()
def search(rt):
    from coord_descent_final_multisuite_2026_08_24 import BIT_OF_K, payload_bytes

    rows = {r['layer']: r for r in rt.job['rows']}
    ladder = [*SCALAR_BITS, *VECTOR_SIZES]
    lower = dict(zip(ladder, ladder[1:]))
    state = dict.fromkeys(rows, ladder[0])
    params = {n: int(r['params']) for n, r in rows.items()}
    scopes = {s: [n for n in rows if rows[n]['scope'] == s] for s in ('vlm', 'dit')}
    core = rt.policy()
    batches = rt.batches(core, 'fitting_allocation')
    refs = [rt.action(core, batch, 7000 + i).double() for i, batch in enumerate(batches)]
    rt.install(core, [dict(row, k=state[name]) for name, row in rows.items()])

    def assign(name, k):
        if k in SCALAR_BITS:
            path = scalar_path(rt.root, name, SCALAR_BITS[k])
            weight = torch.load(path, map_location='cpu', weights_only=True)['weight']
        else:
            path = vector_path(rt.root, dict(rows[name], k=k))
            packed = torch.load(path, map_location='cpu', weights_only=True)['packed']
            weight = decode_fixed(packed, rt.device)
        core.model.get_submodule(name).weight.copy_(weight)

    def error():
        values = []
        for i, batch in enumerate(batches):
            action = rt.action(core, batch, 7000 + i).double()
            values.append((action - refs[i]).norm() / refs[i].norm().clamp_min(1e-9))
        value = torch.stack(values).mean().item()
        if not math.isfinite(value):
            raise ValueError('Nonfinite decoded-action error during allocation')
        return value

    def nominal():
        return sum(params[n] * BIT_OF_K[k] for n, k in state.items()) / sum(params.values())

    target = float(rt.job['bits'])
    steps = list(range(39, round(target * 10), -1))
    def floor():
        boundary = steps[0] / 10 if steps else target
        return max(b for b in BIT_OF_K.values() if 1 <= b < boundary - 1e-9)

    rank, world = dist.get_rank(), dist.get_world_size()
    remaining = {}
    accepted = 0
    while nominal() > target + 1e-9:
        limit = floor()
        if not remaining or accepted >= 100:
            base = error()
            candidates = [n for n, k in state.items() if k in lower and BIT_OF_K[lower[k]] >= limit]
            local = {}
            for n in candidates[rank::world]:
                k = state[n]
                assign(n, lower[k])
                local[n] = error() - base
                assign(n, k)
            results = [None] * world
            dist.all_gather_object(results, local)
            remaining = {n: delta for part in results for n, delta in part.items()}
            accepted = 0
            if not remaining:
                raise ValueError('No legal precision change within the requested budget')
        active = [s for s, names in scopes.items() if any(n in remaining for n in names)]
        def component_bits(scope):
            names = scopes[scope]
            return sum(payload_bytes(params[n], state[n]) * 8 for n in names) / sum(params[n] for n in names)
        scope = max(active, key=lambda s: (component_bits(s), s))
        def score(n):
            saved = payload_bytes(params[n], state[n]) - payload_bytes(params[n], lower[state[n]])
            return remaining[n] / saved, n
        n = min((n for n in scopes[scope] if n in remaining), key=score)
        state[n] = lower[state[n]]
        assign(n, state[n])
        del remaining[n]
        accepted += 1
        while steps and nominal() <= steps[0] / 10 + 1e-12:
            steps.pop(0)
        if floor() != limit:
            remaining.clear()
    if rank == 0:
        write_allocation(rt.root / 'allocation.csv',
                         [dict(row, bit=f'{BIT_OF_K[state[n]]:.2f}', k=state[n]) for n, row in rows.items()])
