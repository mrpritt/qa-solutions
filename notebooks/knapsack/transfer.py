"""Select shared normalized QAOA angles on seeds 1–8; test on 9–16."""
import argparse
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import torch

from qaoa import QAOA, knapsack_ising, strongly_correlated_knapsack
from sweep import LEVELS, init_worker
import sweep

SHOTS = 1024
DEPTHS = 1, 2, 3
SHORTLIST = 5


def optimum(v, w, capacity):
    values = torch.zeros(capacity + 1, dtype=torch.int64)
    for value, weight in zip(v, w):
        if weight <= capacity:
            values[weight:] = torch.maximum(values[weight:], values[:-weight] + value)
    return values[-1].item()


def setup(seed, rule, *, evaluation=False):
    v, w, capacity = strongly_correlated_knapsack(10, seed=seed)
    _, penalty, h, zz = knapsack_ising(v, w, capacity, penalty_rule=rule)
    local = [abs(value) for value in h]
    for i, j, value in zz:
        local[i] += abs(value)
        local[j] += abs(value)
    model = QAOA(h, zz, device=sweep.device)
    if not evaluation:
        return model, max(local)
    device = model.device
    quantiles = torch.rand(SHOTS, generator=torch.Generator().manual_seed(17000 + seed),
                           dtype=torch.float64).to(device)
    return (model, max(local), penalty, capacity, optimum(v, w, capacity), quantiles,
            torch.arange(len(v), device=device), torch.tensor(v, device=device),
            torch.tensor(w, device=device))


def score(state, data):
    return score_probabilities(state.abs().square(), data)


def score_probabilities(probabilities, data):
    _, _, _, capacity, best, uniforms, shifts, v, w = data
    # Sample the item marginal, ignoring the slack bits. No objective table.
    distribution = probabilities.reshape(-1, 1 << len(v)).sum(dim=0)
    cdf = distribution.cumsum(0)
    shots = torch.searchsorted(cdf, uniforms * cdf[-1])
    bits = (shots[:, None] >> shifts) & 1
    feasible = (bits * w).sum(dim=1) <= capacity
    profits = (bits * v).sum(dim=1) * feasible
    return torch.stack((1 - profits.double().mean() / best, feasible.double().mean(),
                        1 - profits.max().double() / best))


@torch.inference_mode()
def train(task):
    rule, seed, gamma0, beta0, normalized = task
    key = rule, seed
    if key not in sweep.models:
        sweep.models[key] = setup(seed, rule)
    data = sweep.models[key]
    model, scale, *_ = data
    rows = []

    def visit(state, betas, gammas):
        energy = model.energy(state)
        rows.append(((betas, gammas), energy / scale if normalized else energy))
        if len(betas) < max(DEPTHS):
            for gamma in LEVELS:
                cost = model.cost(state, gamma / scale)
                for beta in LEVELS:
                    visit(model.mixer(cost, beta), (*betas, beta), (*gammas, gamma))

    visit(model.layer(model.initial(), beta0, gamma0 / scale), (beta0,), (gamma0,))
    return seed, list(zip((key for key, _ in rows), torch.stack([gap for _, gap in rows]).tolist()))


@torch.inference_mode()
def evaluate(task):
    rule, seed, winners = task
    data = setup(seed, rule, evaluation=True)
    model, scale, penalty, _, best, *_ = data
    initial = model.initial()
    uniform_gap, uniform_feasibility, uniform_best_gap = score(initial, data).tolist()
    rows = []
    for depth, (betas, gammas) in winners.items():
        state = initial
        for beta, gamma in zip(betas, gammas):
            state = model.layer(state, beta, gamma / scale)
        gap, feasibility, best_gap = score(state, data).tolist()
        rows.append(dict(seed=seed, depth=depth, gap=gap, feasibility=feasibility,
                         optimum=best, penalty=penalty, gamma_scale=scale, best_gap=best_gap,
                         uniform_gap=uniform_gap, uniform_feasibility=uniform_feasibility,
                         uniform_best_gap=uniform_best_gap))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--normalized-energy", action="store_true",
                        help="rank by mean normalized energy only and save all grid scores")
    args = parser.parse_args()
    count = min(2, torch.cuda.device_count())
    if count < 1:
        parser.error("CUDA required")
    start = perf_counter()
    context = mp.get_context("spawn")
    devices = context.Queue()
    for i in range(count):
        devices.put(i)
    results = {}
    with context.Pool(count, initializer=init_worker, initargs=(devices,)) as pool:
        for rule in ("repair", "incumbent"):
            seeds = sorted(range(1, 9), key=lambda s: knapsack_ising(
                *strongly_correlated_knapsack(10, seed=s))[0], reverse=True)
            if args.smoke:
                seeds, prefixes = [1], [(1 / 3, 1 / 3)]
            else:
                prefixes = list(product(LEVELS, repeat=2))
            tasks = [(rule, seed, *prefix, args.normalized_energy)
                     for seed in seeds for prefix in prefixes]
            energies = {}
            for t, (seed, rows) in enumerate(pool.imap_unordered(train, tasks), 1):
                for key, energy in rows:
                    energies.setdefault(key, {})[seed] = energy
                if t % 16 == 0 or t == len(tasks):
                    print(f"{rule}: {t}/{len(tasks)} prefixes, {perf_counter()-start:.1f}s", flush=True)
            winners, training = {}, []
            means = [(sum(by_seed[s] for s in seeds) / len(seeds), key)
                     for key, by_seed in energies.items()]
            for depth in DEPTHS:
                candidates = sorted((energy, key) for energy, key in means
                                    if len(key[0]) == depth)[:SHORTLIST]
                evaluations = pool.map(evaluate, [(rule, seed, dict(enumerate(
                    (key for _, key in candidates), 1))) for seed in seeds])
                shortlist = []
                for rank, (energy, (betas, gammas)) in enumerate(candidates, 1):
                    gap = sum(rows[rank - 1]['gap'] for rows in evaluations) / len(seeds)
                    shortlist.append(dict(energy_rank=rank, energy=energy, gap=gap,
                                          beta=betas, scaled_gamma=gammas))
                winner = shortlist[0] if args.normalized_energy else min(
                    shortlist, key=lambda row: (row['gap'], row['energy_rank']))
                winners[depth] = winner['beta'], winner['scaled_gamma']
                training.append(dict(depth=depth, winner=winner, shortlist=shortlist))
            validation_seeds = [9] if args.smoke else list(range(9, 17))
            validation = [row for rows in pool.map(evaluate, [(rule, seed, winners)
                          for seed in validation_seeds]) for row in rows]
            results[rule] = dict(training=training, validation=validation)
            if args.normalized_energy:
                results[rule]['grid'] = [dict(beta=betas, scaled_gamma=gammas, energy=energy)
                                         for energy, (betas, gammas) in sorted(means)]
            args.output.write_text(json.dumps(dict(shots=SHOTS, smoke=args.smoke,
                normalized_energy=args.normalized_energy, levels=LEVELS,
                seconds=perf_counter()-start, results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
