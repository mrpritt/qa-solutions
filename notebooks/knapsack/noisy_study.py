"""Evaluate frozen ideal angles and retrain depth 3 at epsilon=0.01."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
import torch

from noisy import NoisyQAOA
from sweep import init_worker
from transfer import score_probabilities, setup

LEVELS = tuple(10.**-k for k in range(2, 7))


@torch.inference_mode()
def assess(task):
    seed, epsilon, angles, trajectories, mode = task
    data = setup(seed, 'repair', evaluation=True)
    model, scale = data[:2]
    beta, gamma = np.split(np.asarray(angles), 2)
    noisy = NoisyQAOA(model)
    p = noisy.distribution(beta, gamma / scale, epsilon, trajectories, 27000 + seed)
    # Repeat packing draws against the estimated noisy distribution.
    model, scale, penalty, capacity, optimum, uniforms, shifts, v, w = data
    scores = [score_probabilities(p, data)]
    rng = torch.Generator().manual_seed(47000 + seed)
    for _ in range(7):
        draws = torch.rand(uniforms.shape, dtype=uniforms.dtype, generator=rng).to(model.device)
        scores.append(score_probabilities(p, (model, scale, penalty, capacity, optimum,
                                               draws, shifts, v, w)))
    gap, feasibility, best_gap = torch.stack(scores).mean(dim=0).tolist()
    depth, cx = noisy.gate_counts(len(beta))
    return dict(seed=seed, epsilon=epsilon, p=len(beta), mode=mode, gap=gap,
                best_gap=best_gap, feasibility=feasibility, circuit_depth=depth, cx=cx,
                packing_trials=[row.tolist() for row in scores],
                energy=(model.expected_energy(p) / scale).item())


@torch.inference_mode()
def train(angles, trajectories, budget):
    models = [(seed, *setup(seed, 'repair')) for seed in range(1, 9)]
    models = [(seed, NoisyQAOA(model), scale) for seed, model, scale in models]
    best, trace = None, []

    def objective(angles):
        nonlocal best
        beta, gamma = np.split(angles, 2)
        energies = []
        for seed, noisy, scale in models:
            p = noisy.distribution(beta, gamma / scale, LEVELS[0], trajectories, 37000 + seed)
            energies.append(noisy.model.expected_energy(p) / scale)
        energy = torch.stack(energies).mean().item()
        trace.append(energy)
        if best is None or energy < best[0]:
            best = energy, angles.tolist()
        if len(trace) % 8 == 0:
            print(f'noisy training: {len(trace)}/{budget}, best energy {best[0]:.6f}', flush=True)
        return energy

    minimize(objective, angles, method='COBYLA', bounds=[(0., 1.)] * len(angles),
             options=dict(maxiter=budget, rhobeg=.15))
    return dict(angles=best[1], energy_trace=trace, trajectories=trajectories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    grid = json.loads(args.grid.read_text())
    if not grid['normalized_energy']:
        parser.error('supply the normalized-energy grid results')
    frozen = {row['depth']: row['winner']['beta'] + row['winner']['scaled_gamma']
              for row in grid['results']['repair']['training']}
    seeds = [9] if args.smoke else range(9, 17)
    levels = LEVELS[:1] if args.smoke else LEVELS
    count = min(2, torch.cuda.device_count())
    if not count:
        parser.error('CUDA required')
    ctx = mp.get_context('spawn')
    devices = ctx.Queue()
    for i in range(count):
        devices.put(i)
    trajectories = 2 if args.smoke else 128
    records, start = [], perf_counter()
    with ctx.Pool(count, initializer=init_worker, initargs=(devices,)) as pool:
        tasks = [(seed, eps, angles, trajectories, 'frozen')
                 for eps in levels for angles in frozen.values() for seed in seeds]
        for row in pool.imap_unordered(assess, tasks):
            records.append(row)
            if len(records) % 24 == 0:
                print(f'frozen: {len(records)}/{len(tasks)} ({perf_counter()-start:.1f}s)', flush=True)
        output = dict(smoke=args.smoke, eval_trajectories=trajectories, frozen=records)
        args.output.write_text(json.dumps(output, indent=2) + '\n')
        training = pool.apply(train, (frozen[3], 2 if args.smoke else 16, 8 if args.smoke else 48))
        validation = pool.map(assess, [(seed, LEVELS[0], training['angles'], trajectories, 'retrained')
                                       for seed in seeds])
        output.update(training=training, validation=validation, seconds=perf_counter()-start)
        args.output.write_text(json.dumps(output, indent=2) + '\n')
        print(f'finished in {output["seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
