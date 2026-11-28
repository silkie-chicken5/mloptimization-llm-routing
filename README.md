# mloptimization-llm-routing

Which LLM should answer a prompt when you care about answer quality, API cost and carbon emissions at the same time?

We take 5,000 prompts from RouterBench (MMLU, HellaSwag, ARC, GSM8K, MBPP), each answered by five open models
(Mistral-7B, WizardLM-13B, Mixtral-8x7B, Yi-34B, Llama-2-70B). Each answer gets a reward:

```
reward = quality - λ_dollar * dollar_cost - λ_carbon * carbon_cost
```

Then we learn a router that picks a model from simple prompt features (task, length, numbers, questions, code).
The main model is an optimal policy tree (Interpretable AI). We compare it with a greedy CART-style policy tree,
a k-nearest-neighbor router, the best single model, the cheapest model, and an oracle that always knows the best model.

## Setup

Python (3.11+):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Julia with the IAI system image (needs an IAI license):

```bash
julia +1.11.6/IAI/3.2.2 --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Running it

Run everything from the repo root, in this order. Each step reads the files the previous steps wrote.

1. `python download_data.py`: downloads RouterBench into `data/raw/`.
2. `python process_data.py`: samples prompts and adds energy and carbon cost. Writes `pairs.csv`, `prompts.csv` and one `rewards_<scenario>.csv` per scenario to `data/processed/`.
3. `julia +1.11.6/IAI/3.2.2 analysis/policy_trees.jl`: the main experiment. Fits and tunes both trees for each scenario and scores them with the baselines on the test set. Writes `comparison.csv`, `outcomes_by_method.csv`, `routing_by_task.csv`, `test_picks.csv` and the tree diagrams (`tree_*.html`).
4. `python analysis/knn_router.py`: the KNN baseline. Writes `knn_picks.csv` and `knn_summary.csv`.
5. `python analysis/bootstrap.py`: 95% bootstrap intervals for the test results, using the picks from steps 3 and 4. Writes `bootstrap_reward.csv` and `bootstrap_outcomes.csv`.
6. `julia +1.11.6/IAI/3.2.2 analysis/sweep_lambda.jl`: refits the trees over a grid of λ values for the tradeoff plots. Writes `lambda_sweep.csv`.
7. `julia +1.11.6/IAI/3.2.2 analysis/depth_comparison.jl`: optimal vs greedy tree at each fixed depth. Writes `depth_comparison.csv` and `depth_differences.csv`.
8. `python make_plots.py`: makes all the figures in `results/` from the CSVs above.

Steps 6 and 7 only need step 2, so you can run them at any point after it.

## Layout

```
config.toml        seed, sample size, energy and carbon inputs, λ scenarios, tree grids, λ sweep
download_data.py
process_data.py
analysis/
  baselines.jl     shared Julia code: data loading, baselines, scoring helpers, tree tuning
  policy_trees.jl  sweep_lambda.jl  depth_comparison.jl
  knn_router.py    bootstrap.py
make_plots.py
data/processed/    outputs of process_data.py (data/raw/ is not tracked)
results/           every CSV, tree diagram and figure
```

To change the scenarios, edit `[lambdas]` in `config.toml`. For a different sample size, split or tree grid, edit the matching setting there too, then rerun from step 2.

| Scenario | λ_dollar | λ_carbon |
|---|---|---|
| quality_first | 100 | 100 |
| balanced | 1,000 | 1,000 |
| monetary_efficiency_first | 3,000 | 3,000 |
| carbon_first | 0 | 100,000 |
| social_efficiency_first | 1,000 | 5,000 |
