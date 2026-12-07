"""Compare uniform random and scrambled Sobol angle search at depth 3."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import qmc
import torch

from optimize import objective
from sweep import init_worker
from transfer import evaluate, setup
import sweep


def batch(task):
    rule, points = task
    if rule not in sweep.models:
        sweep.models[rule] = [setup(seed, rule) for seed in range(1, 9)]
    return [objective(sweep.models[rule], point, False) for point in points]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--power', type=int, default=12)
    parser.add_argument('--seed', type=int, default=1701)
    args = parser.parse_args()
    count = min(2, torch.cuda.device_count())
    if not count:
        parser.error('CUDA required')
    ctx = mp.get_context('spawn')
    devices = ctx.Queue()
    for i in range(count):
        devices.put(i)
    designs = {'random': np.random.default_rng(args.seed).random((2**args.power, 6)),
               'sobol': qmc.Sobol(6, scramble=True, seed=args.seed).random_base2(args.power)}
    results = []
    with ctx.Pool(count, initializer=init_worker, initargs=(devices,)) as pool:
        for rule in ('repair', 'incumbent'):
            for name, design in designs.items():
                start = perf_counter()
                chunks = [(rule, design[i:i+16]) for i in range(0, len(design), 16)]
                scores = []
                for part in pool.imap(batch, chunks):
                    scores.extend(part)
                    if len(scores) % 256 == 0:
                        print(f'{rule} {name}: {len(scores)}/{len(design)} ({perf_counter()-start:.1f}s)', flush=True)
                seconds = perf_counter() - start
                winner = int(np.argmin(scores))
                angles = design[winner].tolist()
                validation = [rows[0] for rows in pool.map(evaluate, [(rule, seed,
                    {3: (angles[:3], angles[3:])}) for seed in range(9, 17)])]
                results.append(dict(rule=rule, method=name, depth=3, seed=args.seed,
                                    seconds=seconds, energy=scores[winner], best=angles,
                                    validation=validation, scores=scores))
                args.output.write_text(json.dumps(results, indent=2) + '\n')
                print(f'{rule} {name}: finished in {seconds:.1f}s', flush=True)


if __name__ == '__main__':
    main()
