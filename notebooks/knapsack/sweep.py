"""Four-level ideal QAOA warm-up; split first-layer prefixes across GPUs."""
import argparse
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import torch

from qaoa import QAOA, knapsack_ising, strongly_correlated_knapsack

LEVELS = (0., 1 / 3, 2 / 3, 1.)


def instance(seed):
    return knapsack_ising(*strongly_correlated_knapsack(10, seed=seed))


def init_worker(devices):
    global device, models
    torch.set_num_threads(1)
    device = f"cuda:{devices.get()}"
    models = {}


@torch.inference_mode()
def sweep_prefix(task):
    seed, first_gamma, first_beta = task
    if seed not in models:
        _, _, h, zz = instance(seed)
        # Scale by the largest sum of absolute coefficients incident on one qubit.
        local = [abs(value) for value in h]
        for i, j, value in zz:
            local[i] += abs(value)
            local[j] += abs(value)
        models[seed] = QAOA(h, zz, device=device), max(local)
    model, scale = models[seed]
    best = [None] * 3

    def visit(state, betas, gammas):
        depth = len(betas)
        energy = model.energy(state).item()
        row = (energy, betas, gammas)
        if best[depth - 1] is None or row < best[depth - 1]:
            best[depth - 1] = row
        if depth < 3:
            for gamma in LEVELS:
                cost_state = model.cost(state, gamma / scale)
                for beta in LEVELS:
                    visit(model.mixer(cost_state, beta), (*betas, beta), (*gammas, gamma))

    state = model.layer(model.initial(), first_beta, first_gamma / scale)
    visit(state, (first_beta,), (first_gamma,))
    return seed, scale, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    count = min(torch.cuda.device_count(), 2)
    if count < 1:
        parser.error("a CUDA GPU is required")
    seeds = sorted(range(1, 9), key=lambda seed: instance(seed)[0], reverse=True)
    tasks = list(product(seeds, LEVELS, LEVELS))
    best = {}
    start = perf_counter()
    context = mp.get_context("spawn")
    devices = context.Queue()
    for i in range(count):
        devices.put(i)
    with context.Pool(count, initializer=init_worker, initargs=(devices,)) as pool:
        for finished, (seed, scale, rows) in enumerate(pool.imap_unordered(sweep_prefix, tasks), 1):
            for depth, row in enumerate(rows, 1):
                key = (seed, depth)
                if key not in best or row < best[key][0]:
                    best[key] = row, scale
            if finished % 16 == 0:
                print(f"{finished}/{len(tasks)} prefixes, {perf_counter() - start:.1f}s", flush=True)
    results = []
    for (seed, depth), ((energy, betas, gammas), scale) in sorted(best.items()):
        results.append(dict(seed=seed, depth=depth, energy=energy, beta=betas,
                            scaled_gamma=gammas, gamma_scale=scale,
                            gamma=[gamma / scale for gamma in gammas]))
    elapsed = perf_counter() - start
    args.output.write_text(json.dumps(dict(seconds=elapsed, levels=LEVELS, results=results), indent=2) + "\n")
    print(f"Wrote {args.output} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
