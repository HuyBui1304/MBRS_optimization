# Optimize Mapper Rough Set

Research code and experiment outputs for optimizing Mapper/Rough Set workflows.

## Structure

- `code/dataset/`: input datasets used by the experiments.
- `code/optimize_mapper_roughset/mapper/`: notebooks, result logs, summary tables, and baseline scripts.
- `code/optimize_mapper_roughset/kepler-mapper/kmapper/`: local modified KeplerMapper package used by the experiments.
- `extract_pso_results.py`: parses PSO result logs and prints the best run per dataset.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts add the local `kepler-mapper` folder to `sys.path`, so no separate package install is required for the bundled custom `kmapper`.

## Run

Run all baseline comparisons:

```bash
cd code/optimize_mapper_roughset/mapper/baseline
python run_all_baselines.py
```

Summarize PSO result logs:

```bash
python extract_pso_results.py
```

Notebook outputs have been cleared to keep the repository small. Re-run notebooks locally to regenerate figures and outputs.
