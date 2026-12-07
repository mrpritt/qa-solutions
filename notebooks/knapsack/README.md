# Project 2 example solution — 0–1 knapsack

Start with [knapsack.ipynb](knapsack.ipynb). Open it from this directory with a Jupyter kernel that has PyTorch installed, or read the Markdown cells without running anything. The notebook does not start the experiments. The simulator and experiment drivers are separate Python modules; Qiskit is not required for this example.

## Reproduce the experiments

From `exercises/src/qa-017/`, use an environment with Python, CUDA-enabled PyTorch, NumPy, SciPy, and (for the plots) Matplotlib. The frozen runs used PyTorch 2.12.0+cu130 and SciPy 1.17.1 on two RTX 4060 Ti GPUs. The drivers use up to two CUDA devices. Write reruns to a separate directory:

```sh
mkdir -p rerun
python sweep.py rerun/individual-grid.json
python transfer.py rerun/shortlist-grid.json
python transfer.py --normalized-energy rerun/normalized-grid.json
python optimize.py --budget 512 rerun/shortlist-grid.json rerun/optimizers.json
python sample_search.py --power 12 --seed 1701 rerun/sample-search.json
python noisy_study.py rerun/normalized-grid.json rerun/noisy-study.json
python plots.py rerun
```

The optimizer run originally used the rank-one point from the old energy shortlist as its grid start, plus three seeded random starts. Its actual tuning objective was normalized mean energy. The later normalized-grid run was selected by that same objective. The two grid protocols picked identical deployed depth-3 settings; the first-hit curves therefore overlap.

`results/v1/` contains the two figures from the original runs. The commands above regenerate the experiment data and figures in `rerun/`.
