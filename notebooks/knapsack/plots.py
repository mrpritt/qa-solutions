"""Render the first-hit profile and noisy-study summary from saved results."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def replay(directory):
    import torch

    import sweep
    from transfer import SHOTS, setup

    rule = 'repair'
    angles = {}
    for tag, name in [('shortlist-grid', 'Old grid'), ('normalized-grid', 'New grid')]:
        record = json.loads((directory / f'{tag}.json').read_text())
        winner = record['results'][rule]['training'][2]['winner']
        angles[name] = winner['beta'], winner['scaled_gamma']
    for tag in ('optimizers', 'sample-search'):
        for row in json.loads((directory / f'{tag}.json').read_text()):
            if row['rule'] == rule and row['depth'] == 3:
                angles[row['method']] = row['best'][:3], row['best'][3:]
    hits = {name: [] for name in [*angles, 'Uniform']}
    sweep.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(1)
    with torch.inference_mode():
        for seed in range(9, 17):
            model, scale, _, capacity, optimum, uniforms, shifts, v, w = setup(seed, rule, evaluation=True)
            initial = model.initial()
            for name in hits:
                state = initial
                if name in angles:
                    for b, g in zip(*angles[name]):
                        state = model.layer(state, b, g / scale)
                cdf = state.abs().square().reshape(-1, 1 << len(v)).sum(dim=0).cumsum(0)
                draws = torch.searchsorted(cdf, uniforms * cdf[-1])
                assert len(draws) == SHOTS
                bits = (draws[:, None] >> shifts) & 1
                profits = ((bits * v).sum(1) * ((bits * w).sum(1) <= capacity)).tolist()
                hits[name].append(profits.index(optimum) + 1 if optimum in profits else None)
    return hits


def first_hit_plot(hits, path):
    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    styles = [
        ('Old grid', 'Old grid: energy shortlist, then gap', '#0072b2', '-', 4),
        ('New grid', 'New grid: normalized energy only', '#56b4e9', '--', 2),
        ('COBYLA', 'COBYLA', '#009e73', '--', 2), ('L-BFGS-B', 'L-BFGS-B', '#cc79a7', '-.', 2),
        ('Powell', 'Powell', '#e69f00', '-', 2),
        ('random', 'Random angle search', '#d55e00', (0, (5, 2, 1, 2)), 2),
        ('sobol', 'Scrambled Sobol angle search', '#6a3d9a', (0, (2, 2)), 2),
        ('Uniform', 'Uniform packing sampler', '#555555', ':', 2),
    ]
    for key, label, color, style, width in styles:
        times = sorted(t for t in hits[key] if t is not None)
        fractions = [i / len(hits[key]) for i in range(len(times) + 1)]
        ax.step([0, *times, 1024], [*fractions, fractions[-1]], where='post', label=label,
                color=color, linestyle=style, linewidth=width,
                zorder={'Old grid': 4, 'New grid': 5}.get(key, 2))
    ax.set(xlim=(0, 1024), ylim=(0, 1.05), xticks=range(0, 1025, 128),
           yticks=[i / 8 for i in range(9)], xlabel='Number of packing draws',
           ylabel='Held-out instances solved to optimality', title='Frozen depth-3 settings')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.22)
    ax.legend(loc='center left', bbox_to_anchor=(1, .5), frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def noise_plot(data, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout='constrained')
    levels = sorted({row['epsilon'] for row in data['frozen']})
    for ax, metric, title in zip(axes, ('energy', 'gap', 'best_gap'),
                                 ('Normalized energy', 'Gap per draw', 'Best-of-1,024 gap')):
        for p in (1, 2, 3):
            values = [mean(r[metric] for r in data['frozen'] if r['epsilon'] == e and r['p'] == p)
                      for e in levels]
            ax.semilogx(levels, values, 'o-', label=f'Frozen p={p}')
        ax.scatter(levels[-1], mean(r[metric] for r in data['validation']), marker='*', s=110,
                   color='black', label='Retrained p=3', zorder=4)
        ax.set(title=title, xlabel='Two-qubit depolarizing strength')
        if metric != 'energy':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.22)
    axes[0].legend(fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory
    path = directory / 'first-hits.json'
    if path.exists():
        hits = json.loads(path.read_text())
        if 'Grid' in hits:  # Frozen v1 file predates separate labels for identical settings.
            hits['Old grid'] = hits['New grid'] = hits['Grid']
    else:
        hits = replay(directory)
        path.write_text(json.dumps(hits, indent=2) + '\n')
    first_hit_plot(hits, directory / 'optimality-profile.png')
    noise_plot(json.loads((directory / 'noisy-study.json').read_text()), directory / 'noise-profile.png')


if __name__ == '__main__':
    main()
