# CLAUDE.md — gnn_for_aml

The thesis pipeline of the notebook-era repository `gnn_for_fraudulent_patterns` rebuilt as one small, plain-Python
repository (configuration by Hydra), runnable on Cineca by the co-supervisor with `git pull` + one command per step,
and on a laptop or Kaggle for single runs. Anyone starting from the two raw IBM files must get the thesis numbers
from this repo alone. `README.md` is the user manual; `EXPERIMENTS.md` tracks what ran from here. The sister
repository is archived in `../../Master Thesis Archive/gnn_for_fraudulent_patterns` and is **read-only
reference**: its `Data/` is the reference output of `prepare_data.py`, its `CLAUDE.md` holds the thesis rules this
repo inherits (fixed architecture, evaluation protocol, leakage rules). The thesis question, the writing style and
the map of the folders are in the parent `../CLAUDE.md`.

## Rules

- **Simple and small.** Plain functions; three entry points (`prepare_data.py` once, `run.py` for every run,
  `aggregate.py` during and after a GNN search); one package `pipeline/` with one folder per model (`gnn`, `lightgbm`,
  `mlp`), each holding `model.py`, `train.py`, `tune.py`, and `pipeline/tune.py` for the search every model shares;
  YAML for every knob. No class hierarchies, no decorators beyond `@hydra.main`, no test-only flags, no code read
  from yaml at import time. Keep the Python near its current size (~1,700 lines); delete code rather than add
  options. A function takes only the arguments a caller in this repo passes. Asserts only where a wrong value would
  silently corrupt a result. Docstrings of one line (two where the why needs it); comments only for a non-obvious
  why, in one short sentence. The code is read by the co-supervisor and by reviewers when it is published.
- **Names say what the thing holds**, in plain words: `prepare_data.py`, `feature_config/`, `machine/leonardo.yaml`,
  `tuning/gnn/search.yaml`, `node_encoding`, `gfp_sheet`. No tool names, no paper authors, no version tags, no
  abbreviations an outsider cannot expand. Thesis vocabulary readers will search for is kept: `recipe.json` (the
  frozen winner), `c1..c7`, the run name `<model>_mp-<mp>_readout-<ro>_dir-in[...]`, `fx_rates.csv`. Every yaml
  starts with one comment line saying what it is and which mode or EXPERIMENTS.md block uses it.
- **Configuration.** `hyperparameters/gnn/fixed.yaml` = the a-priori architecture of mode train; `gnn/space.yaml` =
  `fixed` + what the search changes + the `search:` block. `hyperparameters/search.yaml` = the search strategy every
  model shares (sampler, pruner, budget), composed into every `space.yaml`. A GNN operator's own search parameters
  are the `space:` block of `conf/model/<operator>.yaml`; their fixed-architecture values are `CONV` in
  `pipeline/gnn/model.py`. What is searched and how lives in these yaml files only, never in Python. LightGBM and the
  MLP have `space.yaml`: a searched winner is never pasted into it, it lives in `recipe.json` (written by mode tune,
  read by mode final), so a search has one source of truth. The one exception is `hyperparameters/lightgbm/fixed.yaml`
  (mode train, used for the Elliptic++ cross-check): fixed values copied once from the HI-Small winner, never searched
  again. The MLP has no mode train.
  `tuning/<model>/{search,final}.yaml` are the saved commands (Hydra's experiment pattern: `# @package _global_` +
  `override /model`, `override /hyperparameters`, the mode and the sweep); LightGBM and the MLP run only through them.
- **One search for every model** (README, "Evaluation protocol"): Optuna TPE + Hyperband, 100 trials per study, no
  early stopping, the score of a trial = its best validation PR-AUC, the winner retrained on train + val for its best
  epoch / round at its frozen threshold. Only the search space differs between models. Every trial, pruned ones too,
  keeps its best epoch, threshold and the seven train / val metrics in the study (`trials.csv`); a GNN trial scores
  validation only (`search.score_train: false`, the train pass is a third of an epoch). Every value in a search space
  needs a source (a paper, official code, or a recorded decision); the list is in `EXPERIMENTS.md`, "Search".
- **`prepare_data.py` reproduces the thesis data files bit for bit** (full rebuild compared file by file on
  30 Oct 2026, `EXPERIMENTS.md` "Data preparation"). The exchange rates are frozen in `conf/fx_rates.csv` and must be
  read with `float_precision='round_trip'` (the default parser is one bit off, which changes the GFP amount
  statistics). `data/` holds the thesis files and is what every run uses. Do not change an operation in
  `prepare_data.py` without redoing that comparison.
- **Two datasets, one pipeline.** `dataset=hi_small` (default) or `dataset=elliptic` (`conf/dataset/`) selects where
  the files and the runs are; the Elliptic++ settings are the `elliptic:` block of `conf/prepare_data.yaml`. Elliptic++
  keeps the HI-Small settings: every difference and its reason is a row of README, "Elliptic++", "What differs from
  HI-Small"; a new difference needs a new row. A graph with `tx_id` is scored and weighted per transaction
  (`pipeline/gnn/train.py`) and split per transaction (`transactions` in `pipeline/data.py`); the HI-Small graphs have
  no `tx_id` and must stay bit-identical. On Elliptic++ the later days are time steps 43-49; `split=random_attempts`
  and `mode=explain` are HI-Small only.
- **Two settings, one code path.** `setting=inductive` (default) uses the three growing graphs; `setting=transductive`
  gives every split all edges for message passing and keeps each split's scored edges and labels
  (`use_whole_graph` in `pipeline/data.py`, built in memory at load time; run name suffix `_transductive`).
  `later_days=true` adds the later days (below) to that graph, never scored (run name suffix `_later-days`).
  `split=random_transactions` gives the splits a stratified random 60 / 20 / 20 of the edges before the cutoff instead of the
  temporal one (`random_split` in `pipeline/data.py`, one fixed split, run name suffix `_split-random-transactions`); the graph
  and its features stay those of the temporal run. `split=random_attempts` is that split with every laundering
  attempt of the patterns file moved whole into one split, 60 / 20 / 20 of the attempts of each typology (the
  `attempts` argument of `random_split`, run name suffix `_split-random-attempts`); every other transaction keeps its
  split of `random_transactions`, which must stay bit-identical. `split=communities` puts every community of accounts
  whole into one split and scores a transaction in the split of its sender (`community_split`, run name suffix
  `_split-communities`). The communities (Louvain) are computed once by `prepare_data.py step=communities` into
  `communities.pt`, from the transactions before the cutoff; no run computes them again, so every run and machine has
  the same split. The transductive setting runs a GNN in mode train and explain only. LightGBM in mode train takes the
  three splits without a setting (it has no message passing) and scores the same rows as the GNNs; its run name gets
  the same `_split-` suffix.
- **Three control switches, one per idea.** `random_rewiring=true` shuffles the receivers among the (sender, receiver)
  pairs, so an account keeps its number of partners and all transactions of a pair move together (`rewire` in
  `pipeline/data.py`, run name suffix `_rewired`; per transaction the batch does not fit the GPU); `edge_feature_noise=true` and
  `node_feature_noise=true` replace `edge_attr` or `x` by standard normal noise (`to_noise`, suffixes `_edge-noise`,
  `_node-noise`). One fixed shuffle and noise draw for every run. They are applied right after the graphs are loaded,
  so they work in any setting and split; a GNN in mode train only, without the later days or a node encoding.
- **Later days: neighbours only, nothing retrained.** `prepare_data.py step=later_days` writes `later_days.pt` (the
  1,108 transactions after the cutoff with the features of the graph files, the laundering attempts of the patterns
  file); `add_later_days` in `pipeline/data.py` appends them to the test graph in memory. `mode=rescore` (a trained
  GNN scores the test rows without and with them) reads the model of the finished run with the same options. A later edge
  is never scored or explained. The graph files and every other mode are untouched.
- **One explanation for every experiment, library methods only.** `mode=explain` (`pipeline/explain.py`): SHAP values
  (`shap.TreeExplainer`) for the LightGBM final, GNNExplainer (PyTorch Geometric) for every trained GNN: README,
  "Explanations". No explanation method of our own. Every model is explained on the same test rows (the transactions of
  the laundering attempts of two or more transactions), by the same rule in every split.
  Two notebooks: `explanations_runs.ipynb` (Kaggle) writes `outputs/explanations/`, `explanations_results.ipynb` reads
  it. Earlier versions are kept, not maintained: `outputs/explanations_group_shapley/` and `outputs/explain/` (still
  cited by the thesis; the second is read by `later_days_results.ipynb` and `random_split_results.ipynb` for its list
  of explained transactions), `notebooks/old/` (not versioned).
- **Speed settings are on by default** in mode train, rescore and explain (`num_workers: 4`, `mixed_precision: true`
  in `hyperparameters/gnn/fixed.yaml`); the search stays in 32-bit (`mixed_precision: false` in `gnn/space.yaml`), and
  `mode=explain` always runs in 32-bit. The grids finished before this default ran without them: README, "Speed
  settings", says which and how to repeat them.
- **Protocol is fixed** (README, "Protocol"). Threshold on validation, test scored once, every metric on three splits,
  `invariant_params` identical within a family. The restructure of 30 Oct 2026 was checked byte-identical against
  the previous `aml_hydra` code on a data slice (every mode, every model); the one deliberate change since is the
  best-epoch rule (validation PR-AUC for every model, `EXPERIMENTS.md` Log). Do not change `pipeline/gnn/model.py`,
  an epoch loop or a search without redoing a slice regression.
- **Every run is idempotent and resumable**: a done marker (`results.json` / `recipe.json`) returns at once;
  `resume.pt` after every epoch; a search keeps its study in `study.log`, and a restarted worker continues the trial it
  was running under the same trial number, so in the same Hyperband bracket (a GNN trial from its `resume.pt`). The cluster relies on it (requeue after the 24 h
  limit, re-running a multirun submits only what is missing). Never start the same `worker` number twice on one study.
- **Tuning never reads the test snapshot** (`splits=('train', 'val')`), and `recipe.json` records
  `test_split_loaded`.
- **Nothing on the cluster is edited by hand**: settings come from `conf/`, the account from `$ACCOUNT`.
- **Local check before any hand-off**: a cumulative data slice in the session scratchpad (the last 40k edges of each
  window, earlier windows as context), `paths.data=<slice> paths.outputs=<scratch>`, every mode, then a multirun
  (`-m`, in-process). Delete scratch outputs; never report their numbers. GNN training on the full data needs a GPU:
  Kaggle or Cineca (README, "Where to run").
- **Git**: never commit or push; propose a one-line commit message and wait. `data/`, `outputs/`, `*.pt`,
  `predictions.csv` stay out.
- **Thesis figures** are made in `notebooks/`, with `plt.style.use('thesis_figures.mplstyle')` and nothing restyled by
  hand, and saved as PDF into `../thesis/figures/` (from a notebook: `FIGURES = '../../thesis/figures'`). The rules
  (one message per figure, fixed colours, no titles) are in `../thesis/CLAUDE.md`, section "Figures".
- Writing style of docs: plain English, short sentences, numbers in tables, no filler.
