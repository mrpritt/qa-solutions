"""Continuous QAOA tuning on fixed training instances, with held-out scoring."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
import torch

import sweep
from sweep import init_worker
from transfer import evaluate, setup


class BudgetExhausted(Exception):
    pass


def hamiltonian(model, state):
    out = torch.zeros_like(state)
    for i, j, value in model.terms:
        signs = model.sign[:, None] if j is None else model.parity[..., None]
        model.blocks(out, i, j).add_(model.blocks(state, i, j) * (value * signs))
    return out


def mixer_hamiltonian(model, state):
    out = torch.zeros_like(state)
    for i in range(model.q):
        zero, one = model.blocks(state, i, None).unbind(1)
        left, right = model.blocks(out, i, None).unbind(1)
        left.add_(one)
        right.add_(zero)
    return out


@torch.inference_mode()
def objective(models, angles, gradient):
    beta, gamma = np.split(angles, 2)
    values = []
    for model, scale in models:
        state = model.initial()
        stages = []
        for b, g in zip(beta, gamma):
            cost = model.cost(state, float(g) / scale)
            state = model.mixer(cost, float(b))
            if gradient:
                stages.append((cost, state))
        if not gradient:
            values.append(model.energy(state) / scale)
            continue
        adjoint = hamiltonian(model, state) / scale
        energy = torch.vdot(state, adjoint).real
        db, dg = [], []
        for b, g, (cost, final) in reversed(list(zip(beta, gamma, stages))):
            db.append(2 * torch.vdot(adjoint, mixer_hamiltonian(model, final)).imag)
            adjoint = model.mixer(adjoint, -float(b))
            dg.append(2 * torch.vdot(adjoint, hamiltonian(model, cost)).imag / scale)
            adjoint = model.cost(adjoint, -float(g) / scale)
        values.append(torch.stack([energy, *reversed(db), *reversed(dg)]))
    result = torch.stack(values).mean(dim=0).cpu().numpy()
    return (float(result[0]), result[1:]) if gradient else float(result)


def optimize(task):
    method, rule, depth, warm, budget = task
    if rule not in sweep.models:
        sweep.models[rule] = [setup(seed, rule) for seed in range(1, 9)]
    models = sweep.models[rule]
    starts = [warm, *np.random.default_rng(17000 + depth).random((3, 2 * depth))]
    records = []
    start_time = perf_counter()
    for index, start in enumerate(starts):
        limit = budget // len(starts)
        best, trace = None, []

        def fun(angles):
            nonlocal best
            if len(trace) >= limit:
                raise BudgetExhausted
            result = objective(models, angles, method == 'L-BFGS-B')
            value = result[0] if method == 'L-BFGS-B' else result
            if best is None or value < best[0]:
                best = value, angles.tolist()
            trace.append([perf_counter() - start_time, best[0]])
            return result

        options = {'maxfun': limit, 'maxiter': limit} if method == 'L-BFGS-B' else (
            {'maxiter': limit} if method == 'COBYLA' else {'maxfev': limit})
        try:
            minimize(fun, start, method=method, jac=method == 'L-BFGS-B',
                     bounds=[(0., 1.)] * (2 * depth), options=options)
        except BudgetExhausted:
            pass
        records.append(dict(start='grid' if index == 0 else f'random-{index}',
                            calls=len(trace), energy=best[0], angles=best[1], trace=trace))
    best = min(records, key=lambda row: row['energy'])
    angles = {depth: (best['angles'][:depth], best['angles'][depth:])}
    training = [evaluate((rule, seed, angles))[0] for seed in range(1, 9)]
    validation = [evaluate((rule, seed, angles))[0] for seed in range(9, 17)]
    return dict(method=method, rule=rule, depth=depth, starts=records, best=best['angles'],
                energy=best['energy'], training=training, validation=validation,
                seconds=perf_counter() - start_time)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--budget', type=int, default=512)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    count = min(2, torch.cuda.device_count())
    if not count or args.budget < 4:
        parser.error('CUDA and a budget of at least four evaluations are required')
    grid = json.loads(args.grid.read_text())['results']
    tasks = [(method, rule, row['depth'], rank_one['beta'] + rank_one['scaled_gamma'], args.budget)
             for method in ('COBYLA', 'L-BFGS-B', 'Powell') for rule, data in grid.items()
             for row in data['training'] for rank_one in [row['shortlist'][0]]
             if not args.smoke or (row['depth'] == 1 and rule == 'repair')]
    context = mp.get_context('spawn')
    devices = context.Queue()
    for i in range(count):
        devices.put(i)
    results = []
    with context.Pool(count, initializer=init_worker, initargs=(devices,)) as pool:
        for row in pool.imap_unordered(optimize, tasks):
            results.append(row)
            args.output.write_text(json.dumps(results, indent=2) + '\n')
            print(f"{len(results)}/{len(tasks)} {row['method']} {row['rule']} p={row['depth']} "
                  f"in {row['seconds']:.1f}s", flush=True)


if __name__ == '__main__':
    main()
