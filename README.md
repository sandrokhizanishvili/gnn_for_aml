# Graph neural networks for anti-money-laundering detection

Master thesis, Sapienza University of Rome.

**Question.** Do engineered graph features help graph neural networks (GNNs) find money laundering in a network of
bank transactions?

**Task.** Each transaction (an edge between two accounts) is labelled laundering or not. Data: IBM AML HI-Small
(Altman et al., NeurIPS 2023), split in time 60 / 20 / 20 into train, validation and test. A second, real dataset,
Elliptic++ (Bitcoin), runs the same grid: section "Elliptic++".

**What is compared.**

| Variable | Values |
|---|---|
| Dataset (`dataset`) | `hi_small` (default) or `elliptic` |
| GNN operator (`model`) | `gin`, `pna`, `gat` (GATv2), `transformer` (graph Transformer); all share one model template |
| Feature configuration (`feature_config`) | `c1`..`c7`: which edge columns enter message passing and the final classifier (table below) |
| Node encoding (`node_encoding`) | `none` or `rwpe16` (random-walk positional encoding) |
| GFP sheet (`gfp_sheet`) | `default` or `tuned` settings of IBM's Graph Feature Preprocessor (GFP) |
| Reverse message passing, port numbers, ego IDs | the three adaptations of Egressy et al. (AAAI 2024); each off by default |
| Hyperparameters | one fixed architecture, then a search with one strategy for every model |
| Baselines without a graph | LightGBM and an MLP on the same 93 inputs |

| Config | Message passing | Final classifier (readout) |
|---|---|---|
| c1 | none | baseline |
| c2 | baseline | baseline |
| c3 | none | baseline + GFP |
| c4 | baseline + GFP | baseline + GFP |
| c5 | baseline | baseline + GFP |
| c6 | baseline | GFP only |
| c7 | none | GFP only |

"Baseline" = the 20 original transaction columns; "GFP" = the engineered graph features.

## Repository structure

```
prepare_data.py                   raw IBM files -> data/
run.py                            one run (mode train | tune | final | check)
aggregate.py                      during / after a GNN search: progress, checks, summaries
conf/
  config.yaml                     defaults of one run
  prepare_data.yaml               data preparation settings
  fx_rates.csv                    frozen USD exchange rates
  dataset/                        where a dataset's files and runs are
    hi_small.yaml                 IBM HI-Small (default)
    elliptic.yaml                 Elliptic++
  model/                          a GNN file also holds the operator's own search parameters
    gin.yaml
    pna.yaml
    gat.yaml
    transformer.yaml
    gps.yaml                      GraphGPS side test (not in the grid or the search)
    lightgbm.yaml
    mlp.yaml
  feature_config/                 which edge columns enter message passing and the readout
    c1.yaml
    c2.yaml
    c3.yaml
    c4.yaml
    c5.yaml
    c6.yaml
    c7.yaml
  hyperparameters/
    search.yaml                   the search strategy every model shares
    gnn/
      fixed.yaml                  the fixed architecture (mode train)
      space.yaml                  the GNN search space shared by every operator
    lightgbm/
      space.yaml                  LightGBM settings + search space
      fixed.yaml                  LightGBM with fixed values (mode train): the search winner, 100 trees
    mlp/
      space.yaml                  MLP settings + search space
  machine/
    local.yaml                    this computer
    kaggle.yaml                   Kaggle paths
    leonardo.yaml                 Cineca paths + SLURM launcher
  tuning/                         saved commands: the model, its hyperparameters file, the mode, the sweep
    gnn/
      search.yaml                 the GNN search
      final.yaml                  the final retrain of its winners
    lightgbm/
      search.yaml
      final.yaml
    mlp/
      search.yaml
      final.yaml
pipeline/
  data.py                         load the snapshots, encodings, the 93-column matrix, the later days
  explain.py                      Shapley values (LightGBM) and GNNExplainer (GNN) for test transactions
  gfp.py                          GFP features (snapml stream) and their normalisation
  metrics.py                      threshold sweep, the seven metrics
  results.py                      output files: results.json, predictions.csv, curves.png
  tune.py                         the search every model shares (Optuna study, trial loop)
  gnn/
    model.py                      the GNN template; only the convolution differs
    train.py                      loaders, epoch loop, resume
    tune.py                       a trial's recipe, the checks of aggregate.py
  lightgbm/
    model.py
    train.py                      the final refit
    tune.py                       one trial
  mlp/
    model.py
    train.py
    tune.py                       one trial
notebooks/
  gnn_fixed_architecture_runs.ipynb      Kaggle GPU runs: one operator x c1..c7
  gnn_fixed_architecture_results.ipynb   tables and plots of the downloaded runs (outputs/train/)
  gnn_fixed_architecture_elliptic_runs.ipynb    Kaggle GPU runs on Elliptic++: one operator x c1..c7
  gnn_transductive_runs.ipynb                   Kaggle GPU runs in the transductive setting: one operator x c1..c7
  elliptic_data_preparation.ipynb        the Elliptic++ data preparation command and what it writes (runs on a laptop)
  EDA_elliptic.ipynb                     the Elliptic++ wallet graph: steps, size, labels, edges per transaction, degrees, split (runs on a laptop)
  lightgbm_elliptic_runs.ipynb           the Elliptic++ LightGBM command and its train / val / test metrics (runs on a laptop)
  lone_and_chain_scores_elliptic.ipynb   test PR-AUC and ROC-AUC of lone illicit transactions and of illicit chains, every Elliptic++ GNN run (runs on a laptop)
  lightgbm_feature_sets_runs.ipynb       the HI-Small LightGBM winner on the baseline columns, the GFP columns, both (runs on a laptop)
  gnn_parameter_matched_gin_runs.ipynb          Kaggle GPU runs: GIN x c1..c7 at hidden 304 (PNA's parameter count)
  gnn_parameter_matched_gat_runs.ipynb          the same for GATv2, hidden 304
  gnn_parameter_matched_transformer_runs.ipynb  the same for the Transformer, hidden 236
  gnn_node_encoding_runs.ipynb           Kaggle GPU runs: the node-encoding study (rwpe16)
  gnn_tuned_gfp_runs.ipynb               Kaggle GPU runs: the tuned-GFP study
  gnn_reverse_ports_ego_gin_runs.ipynb          Kaggle GPU runs: GIN on c2 with reverse message passing, port numbers, ego IDs (alone and together)
  gnn_reverse_ports_ego_pna_runs.ipynb          the same for PNA
  gnn_reverse_ports_ego_gat_runs.ipynb          the same for GATv2
  gnn_reverse_ports_ego_transformer_runs.ipynb  the same for the Transformer
  first_transaction_explanations.ipynb   Kaggle GPU: which inputs make PNA (c2) and LightGBM catch the first transaction of a pattern
  gnn_later_days_runs.ipynb              Kaggle GPU: the trained grid scored again with the days after the cutoff in the test graph; GNNExplainer for PNA on c2
  later_days_results.ipynb               the scores without and with the later days, the Shapley values, the GNNExplainer weights (runs on a laptop)
  mlp_runs.ipynb                         Kaggle GPU: the MLP search, then its final
  EDA.ipynb                              the transaction graph: size, self-loops, degrees (runs on a laptop)
  thesis_figures.mplstyle                the matplotlib style of every thesis figure
environment.yml                   conda environment
data/                             not versioned: raw/, the graphs, rwpe/, gfp_variants/, later_days.pt; elliptic/ = the same for Elliptic++
outputs/                          not versioned: train/, tuning/, final/, rescore/, explain/, logs/; elliptic/ = the Elliptic++ runs
```

## Quick start

```bash
git clone https://github.com/sandrokhizanishvili/gnn_for_aml.git
cd gnn_for_aml
conda env create -f environment.yml
conda activate aml_thesis

python prepare_data.py                      # needs the two raw files in data/raw/ (below)
python run.py mode=check                    # setup test
python run.py model=gin feature_config=c5   # one run
```

The result is in `outputs/train/gin/gin_mp-base_readout-full_dir-in/seed-42/results.json`.

Data:
- Raw files: `HI-Small_Trans.csv` and `HI-Small_accounts.csv` from the Kaggle dataset "IBM Transactions for Anti
  Money Laundering". Ready-made data: Kaggle `sandrokhizanishvili/hi-small-gnn`, `hi-small-rwpe`, `hi-small-gfp-tuned`.
- The GFP step needs IBM `snapml`. Linux: `pip install snapml`, then `python prepare_data.py gfp.python=''`.
  Windows: it runs in WSL; set it up once with `python3 -m venv ~/gfp_env && ~/gfp_env/bin/pip install 'numpy<2' snapml`.
- Finished steps are skipped. The rebuilt files match the thesis data bit for bit.

## How runs work

- One command = one run: `python run.py` plus settings, e.g. `model=pna seed=43`.
- `-m` runs every combination: `-m model=gin,pna feature_config=c1,c2` = 4 runs.
- `mode`: `train` (fixed architecture), `tune` (search), `final` (retrain the search winner), `check` (setup test),
  `rescore` and `explain` (a trained model, with the days after the cutoff in the test graph: "Later days").
- If a run stops, run the same command again: finished runs are skipped, stopped ones continue.
- A search is one Optuna study per model (GNN: per model and config). Jobs can share a study with `worker=<n>`;
  never start the same worker number twice.
- To extend a finished study (e.g. a 10-trial pilot to 100): delete its `recipe.json` and run the search again.

## Experiments

| Experiment | Command | Output |
|---|---|---|
| Fixed-architecture grid (28 runs) | `python run.py -m model=gin,pna,gat,transformer feature_config=c1,c2,c3,c4,c5,c6,c7` | `outputs/train/<model>/` |
| Same grid on Elliptic++ (28 runs; on Kaggle: `notebooks/gnn_fixed_architecture_elliptic_runs.ipynb`) | add `dataset=elliptic` | `outputs/elliptic/train/<model>/` |
| Same grid in the transductive setting (28 runs; on Kaggle: `notebooks/gnn_transductive_runs.ipynb`, once per operator) | add `setting=transductive` | `outputs/train/<model>/*_transductive/` |
| Same grid, five seeds | add `seed=42,43,44,45,46` | `outputs/train/<model>/<run>/seed-<s>/` |
| Node-encoding study (8 runs) | `python run.py -m model=gin,pna,gat,transformer feature_config=c4,c5 node_encoding=rwpe16` | `outputs/train/<model>/*_enc-rwpe16/` |
| Tuned-GFP study (8 runs) | `python run.py -m model=gin,pna,gat,transformer feature_config=c4,c5 gfp_sheet=tuned` | `outputs/train/<model>/*_gfp-tuned/` |
| Reverse message passing, port numbers, ego IDs: each alone and added one after another (24 runs; on Kaggle: the four `notebooks/gnn_reverse_ports_ego_<operator>_runs.ipynb`) | `python run.py -m model=gin,pna,gat,transformer feature_config=c2 paths.outputs=outputs/reverse_ports_ego hyperparameters.num_workers=4 hyperparameters.mixed_precision=true`, then the same with `hyperparameters.port_numbers=true`, with `hyperparameters.ego_ids=true`, with `hyperparameters.reverse_mp=true`, with reverse and ports, with all three | `outputs/reverse_ports_ego/train/<model>/` |
| GNN search (8 studies, 4 workers each = 32 jobs) | `python run.py -m tuning=gnn/search machine=leonardo` | `outputs/tuning/<model>/<run>/` |
| One GNN study, one worker | `python run.py tuning=gnn/search model=gin feature_config=c2` | same |
| Progress, checks and summaries of the GNN search | `python aggregate.py machine=leonardo` | `trials.csv`, `tuning_curves.png` |
| Retrain the winners (40 jobs) | `python run.py -m tuning=gnn/final machine=leonardo` | `outputs/final/<model>/` |
| Later days, data: the transactions after the cutoff with the same features (once, on a laptop) | `python prepare_data.py step=later_days` | `data/later_days.pt` |
| Later days, scores: the trained grid scores the test rows without and with the later days in the graph (28 runs, no training; on Kaggle: `notebooks/gnn_later_days_runs.ipynb`) | `python run.py -m mode=rescore model=gin,pna,gat,transformer feature_config=c1,c2,c3,c4,c5,c6,c7` | `outputs/rescore/<model>/` |
| Later days, explanations: GNNExplainer for a trained GNN (on Kaggle, the same notebook), Shapley values for the LightGBM final (on a laptop); tables in `notebooks/later_days_results.ipynb` | `python run.py mode=explain model=pna feature_config=c2`, `python run.py tuning=lightgbm/final mode=explain` | `outputs/explain/<model>/` |
| LightGBM: search, then the winner × 5 seeds | `python run.py -m tuning=lightgbm/search`, then `python run.py -m tuning=lightgbm/final` | `outputs/tuning/lightgbm/`, `outputs/final/lightgbm/` |
| The LightGBM winner on the baseline columns only, then the GFP columns only (on a laptop: `notebooks/lightgbm_feature_sets_runs.ipynb`) | `python run.py -m tuning=lightgbm/final feature_config=c1,c7 seed=42` | `outputs/final/lightgbm/lightgbm_readout-base/`, `lightgbm_readout-gfp/` |
| LightGBM with fixed values, no search: baseline columns, then baseline + GFP (Elliptic++) | `python run.py -m dataset=elliptic model=lightgbm hyperparameters=lightgbm/fixed feature_config=c1,c3` | `outputs/elliptic/train/lightgbm/` |
| MLP: the same with `mlp` (on Kaggle: `notebooks/mlp_runs.ipynb`) | `python run.py -m tuning=mlp/search`, then `python run.py -m tuning=mlp/final` | `outputs/tuning/mlp/`, `outputs/final/mlp/` |

## Where to run

| Machine | Use for | How |
|---|---|---|
| Laptop (default) | data preparation, LightGBM, MLP, `mode=check` | GPU if there is one, else CPU. GNN training needs a GPU. |
| Kaggle (`machine=kaggle`) | GNN runs, the MLP search | the notebooks below |
| Cineca Leonardo (`machine=leonardo`) | GNN search and final retrain | run the command on a login node; it submits the jobs |

**Kaggle.** Open a notebook in a GPU session, add the dataset `sandrokhizanishvili/hi-small-gnn` as input, Run All:
`gnn_fixed_architecture_runs.ipynb` (set `MODEL`), `gnn_node_encoding_runs.ipynb`, `gnn_tuned_gfp_runs.ipynb` (these
two also need `hi-small-rwpe` and `hi-small-gfp-tuned`), `mlp_runs.ipynb`. Download `/kaggle/working/outputs/` into
`outputs/`. Kaggle loses its files between sessions: to continue a search, put its `outputs/tuning/` back first.
`gnn_fixed_architecture_elliptic_runs.ipynb` is the same grid on Elliptic++: its input is a Kaggle dataset with the
files of `data/elliptic/` (name in `conf/dataset/elliptic.yaml`), its runs are written to `outputs/elliptic/`.
`gnn_transductive_runs.ipynb` runs one operator (`MODEL` in its first cell) on c1..c7 with `setting=transductive`
(same input dataset), with 4 sampling processes and mixed precision (`SPEED`), which the fixed-architecture runs did
not use; it also records the time per epoch and the GPU memory in use.
The three `gnn_parameter_matched_<operator>_runs.ipynb` repeat the fixed-architecture runs with a larger `hidden`
(`hyperparameters.hidden=304` for GIN and GATv2, `236` for the Transformer), so that each operator has PNA's parameter
count within 4.1%. Their runs keep the fixed-architecture run names: download their `results_small.zip`, whose run
folders end in `_h-<hidden>`.
The four `gnn_reverse_ports_ego_<operator>_runs.ipynb` each run one operator on c2 six times: the fixed architecture, each adaptation alone, then
reverse message passing with port numbers, then all three. All six use 4 sampling processes
and mixed precision and are written to `outputs/reverse_ports_ego/`, apart from the fixed-architecture runs. A
notebook also records the GPU memory in use.
`first_transaction_explanations.ipynb` explains finished models instead of training them (GPU, Internet on). Inputs:
`sandrokhizanishvili/hi-small-gnn`, `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` (raw transactions
and patterns), and a dataset with `pna/best.pt` + `pna/results.json` of
`outputs/train/pna/pna_mp-base_readout-base_dir-in/seed-42/` and `lightgbm/seed-<s>/final.txt` of
`outputs/final/lightgbm/lightgbm_readout-full/`. It writes its figures to `/kaggle/working/figures/` and every
computed value (scores, SHAP values, sampled subgraphs, GNNExplainer masks) to `/kaggle/working/values/`.
`gnn_later_days_runs.ipynb` trains nothing: it runs `mode=rescore` for the grid and `mode=explain` for PNA on c2. Inputs:
`sandrokhizanishvili/hi-small-gnn`, `hi-small-later-days` (`later_days.pt`) and `hi-small-grid-models` (the `best.pt`
and `results.json` of the grid runs in their `train/<model>/<run>/seed-42/` folders).

**Cineca (Leonardo Booster).** Activate the environment, then run the commands of "Experiments" with
`machine=leonardo`. Each job gets one GPU for up to 24 h; a job cut by the limit is requeued and continues.
Test the setup first with `python run.py -m mode=check machine=leonardo`: `-m` submits it as a GPU job (the login
nodes have no GPU), and what it printed must end with `OK`.

| Setting | Value |
|---|---|
| Data and outputs | `data/` and `outputs/` in the repository folder, as on a laptop: type the commands there |
| Data kept elsewhere | add `paths.data=<folder>` to the commands |
| Project account | your default; for another, `export ACCOUNT=<account>` in `~/.bashrc` |
| Fewer jobs at once | `hydra.launcher.array_parallelism=<n>` |
| Fewer workers per study | `worker=0` or `worker=0,1` |
| What a job printed | `outputs/logs/<timestamp>/jobs/<job>/<job>_0_log.out` (errors: `_log.err`) |

Bring results back, from the repository folder:
```bash
tar -czf results_small.tar.gz --exclude='*.pt' --exclude='predictions.csv' --exclude='logs' outputs
tar -czf results_predictions.tar.gz $(find outputs/final -name predictions.csv)
```

## Outputs

| Folder | Contents |
|---|---|
| `outputs/train/<model>/<run>/seed-<s>/` | `results.json`, `history.csv`, `curves.png`, `predictions.csv`, `best.pt`, `config.yaml` |
| `outputs/tuning/<model>/<run>/` | `study.log` (the study), `trials.csv` (one row per trial), `tuning_curves.png`, `recipe.json`; GNN and MLP: `t<number>/history.csv` per trial |
| `outputs/final/<model>/<run>/seed-<s>/` | as in `train/`, with `final.pt` (LightGBM: `final.txt`) |
| `outputs/final/<model>/<run>/` | `batch_summary_final.csv`, `seed_summary_final.csv` |
| `outputs/rescore/<model>/<run>/seed-<s>/` | `results.json` (the seven test metrics without the later days, with them, and those saved by the training run), `predictions.csv` (one row per test edge: `prob`, `prob_later_days`), `config.yaml` |
| `outputs/explain/<model>/<run>/seed-<s>/` | `explained.csv` (the explained test transactions, their attempt and typology), `results.json`; LightGBM: `shap_values.npz`; GNN: `edge_weights.csv` (one row per neighbour edge of a transaction), `summary.csv` (one row per transaction) |
| `outputs/logs/<timestamp>/` | overrides of one launch; on Cineca also the job logs |

- Elliptic++ runs have the same folders under `outputs/elliptic/`; a row of their `predictions.csv` is a transaction
  (`tx_id`).
- `<run>` = `<model>_mp-<mp>_readout-<readout>_dir-in`, plus `_enc-rwpe16` or `_gfp-tuned` when used. With reverse
  message passing `_dir-in` becomes `_dir-both`; port numbers add `_ports`, ego IDs `_ego`; the transductive setting
  adds `_transductive` at the end.
  LightGBM and MLP: `lightgbm_readout-full`, `mlp_readout-full`; LightGBM with fixed values, or a final with
  `feature_config=c1` / `c7`: `lightgbm_readout-<readout>`.
- `results.json` holds seven metrics on train, validation and test: F1, precision, recall, PR-AUC, ROC-AUC, and
  precision and recall in the top 5 %. It also stores the threshold, the best epoch and the hyperparameters.
- `recipe.json` is the frozen winner of a search: its values, its best epoch (LightGBM: round) and its validation
  threshold. It is written when the last trial of the study ends.
- `trials.csv` has one row per trial, pruned trials included: its values, state, score, best epoch (LightGBM: round),
  threshold, and the seven metrics on train and validation at that epoch.
- `t<number>/history.csv` holds the same metrics for every epoch of one GNN or MLP trial.
- A GNN trial scores validation only, so its rows have no train metrics: scoring the train rows takes about a third
  of an epoch and the search does not use it. `hyperparameters.search.score_train=true` turns it on.

## Evaluation protocol

**All runs**
- The decision threshold is the one with the best F1 on validation.
- The best epoch is the one with the best validation PR-AUC.
- The test set is scored once, with that epoch and threshold. Searches never load the test set.

**Fixed architecture** (`conf/hyperparameters/gnn/fixed.yaml`)

| Setting | Value |
|---|---|
| Layers, hidden size, dropout | 2, 128, 0.3 |
| Neighbours sampled, batch size | [100, 100], 8,192 edges |
| Training | Adam, learning rate 1e-3 with cosine decay, 20 epochs, positive-class weight 8 |
| Parameters shared by all configs of one operator | GIN 67,587 · GATv2 67,585 · PNA 427,265 · Transformer 133,121 |

**Inductive and transductive setting** (`setting`, default `inductive`)

| | `setting=inductive` | `setting=transductive` |
|---|---|---|
| Edges in message passing, training | the train edges | all edges |
| Edges in message passing, validation | the train and validation edges | all edges |
| Edges in message passing, test | all edges | all edges |
| Edges in the loss and scored per split | the 60 / 20 / 20 split by time | the same edges |

- The transductive graphs are built when a run starts, from the same three graph files; no file is prepared for them.
- Every input column is the same in both settings. Labels are never model inputs.
- `setting=transductive` runs a GNN in mode train, without a node encoding.

**Speed settings** (`fixed.yaml`, on by default in mode train, rescore and explain)

| Setting | What it does |
|---|---|
| `hyperparameters.num_workers=4` | four processes sample the neighbours |
| `hyperparameters.mixed_precision=true` | the forward pass runs in 16-bit numbers; weights and loss stay 32-bit |

- The fixed-architecture grid, the Elliptic++ grid, the parameter-matched, node-encoding and tuned-GFP runs finished
  before this default and ran with `hyperparameters.num_workers=0 hyperparameters.mixed_precision=false`: add the two
  to repeat one of them exactly.
- GNNExplainer always runs in 32-bit: it needs gradients, and 16-bit ones can vanish without a gradient scaler.

**Later days** (`prepare_data.py step=later_days`, then `mode=rescore` and `mode=explain`)

The data are cut on 11 Sep: the 8 later days hold 1,108 transactions, 655 of them laundering, which complete
laundering attempts that started earlier. Of the 73 attempts of two or more transactions that start in the test
window, 64 end in those days. The later days are put back as neighbours only; nothing is trained again.

| | Every other run | `mode=rescore`, `mode=explain` |
|---|---|---|
| Edges in message passing, test | the 5,077,237 edges before the cutoff | the same + the 1,108 later edges |
| Edges scored | the test rows | the same test rows; a later edge is never scored or explained |
| Model | trained in the run | the `best.pt` of the mode train run with the same options |

- `step=later_days` computes the 81 edge columns of the later transactions exactly as for the earlier ones: the
  same GFP settings in one stream over all days, the bank risk and the normalisation of the train rows. It then
  checks that its rows before the cutoff equal `test_graph.pt` and saves only the later rows.
- `mode=rescore` scores the test rows twice with the same settings, without and with the later days, so the
  difference is the later days alone. The saved scores of the training run are kept next to them.
- LightGBM is not scored again: each of its 93 columns looks back in time, so later days cannot change a test score.
- `mode=explain` explains the test transactions of the laundering attempts (two or more transactions) that start in
  the test window. LightGBM: exact Shapley values (TreeSHAP), plus 1,000 random licit test rows as the reference.
  GNN: GNNExplainer on the neighbourhood sampled for each transaction; each neighbour edge gets a weight and is
  marked as same attempt, other laundering or licit, and as a later day or not.

**Reverse message passing, port numbers, ego IDs** (Egressy et al., AAAI 2024; three switches in `fixed.yaml`, off by default)

| Switch | What it adds |
|---|---|
| `hyperparameters.reverse_mp` | A second convolution per layer over the outgoing edges, with its own weights. The outputs of the two convolutions are averaged in every layer. The sampler draws up to 100 incoming and 100 outgoing edges per node and hop. |
| `hyperparameters.port_numbers` | Two edge columns. Each account numbers its counterparties 0, 1, 2, … in the order of their first transaction; an edge carries the sender's number at the receiver and the receiver's number at the sender. Computed per snapshot, standardised on the train snapshot, used in message passing and at the readout. |
| `hyperparameters.ego_ids` | One node column: 1 for the two accounts of every seed edge of the batch, 0 for the other sampled accounts. |

- Each piece follows the authors' code (github.com/IBM/Multi-GNN); everything around the convolution stays the fixed
  architecture.
- Reverse message passing doubles the convolution weights, so the shared parameter counts above do not apply to it.

**Search, the same for every model** (`conf/hyperparameters/search.yaml`, `pipeline/tune.py`)

| Setting | Value |
|---|---|
| Sampler | Optuna TPE (seed 42, multivariate), 5 random start-up trials per bracket |
| Pruner | Hyperband, reduction factor 3, 3 brackets; nothing else stops a trial (no early stopping) |
| Budget | 100 trials per study, the start trial and the start-up trials included |
| A full trial | GNN and MLP: 100 epochs at a constant learning rate; LightGBM: 1,000 rounds. Pruner checks at 4, 12, 36 epochs / 40, 120, 360 rounds |
| Score of a trial | its best validation PR-AUC; that epoch / round, its best-F1 threshold and its metrics are kept (GNN: validation only) |
| Start trial | GNN: the fixed architecture; MLP: a hand-picked point. Never pruned |
| Seeds | one training seed (42) per trial; the winner is retrained with seeds 42-46 |
| Final | the winner is retrained on train + validation for its best epoch / round; the threshold stays the one chosen on validation in the search; test scored once per seed |

- Studies: LightGBM, MLP, and each GNN operator on c2 and on c4 (8 studies).
- A trial that runs out of GPU memory or diverges is recorded without a score and cannot win.
- The search runs in 32-bit numbers (`mixed_precision: false` in `gnn/space.yaml`); a winner is retrained in the
  precision of its search.

**GNN search space** (`conf/hyperparameters/gnn/space.yaml` + `space:` in `conf/model/<operator>.yaml`)

| Shared by every operator | Values |
|---|---|
| Learning rate | 0.0005, 0.001, 0.003, 0.005, 0.01 |
| Hidden size | 64, 128, 256, 512 |
| Message-passing layers | 1 to 10 (neighbours per hop: 100, 100, 50, 50, then 25) |
| Normalisation | none, batch, layer |
| Residual | identity, linear, none |
| Dropout | 0.2, 0.3, 0.5, 0.7 |
| Weight decay | 0, 1e-5, 5e-5, 5e-4, 1e-3, 1e-2 |
| Positive-class weight | 1 to 10 |
| Readout layers, readout width | 1, 2, 3; 0.5, 1, 2 x hidden |
| Activation | ReLU, PReLU, Swish |

| Operator | Its own parameters |
|---|---|
| GIN | `train_eps` true / false; node MLP layers 1 / 2; node MLP width 1 / 2 x hidden |
| GATv2 | heads 1 / 2 / 4 / 8; `share_weights` false / true; attention dropout 0 to 0.5. Self-loops off in the search |
| PNA | degree scalers on / off; towers 1 / 2 / 4; `divide_input` false / true |
| Transformer | heads 1 / 2 / 4 / 8; `beta` (gated skip) false / true; attention dropout 0 to 0.5 |

**LightGBM and MLP baselines** (`conf/hyperparameters/lightgbm/`, `conf/hyperparameters/mlp/`)
- Inputs: the 93 columns the GNN classifier sees (81 edge columns + 6 + 6 account-type one-hots).
- Search spaces: the two `space.yaml` files. The MLP uses the GNN values wherever a setting means the same.
- The LightGBM final also runs on fewer columns: `feature_config=c1` keeps the 20 baseline columns, `c7` the 61 GFP
  columns, each with the 12 account-type columns. The values, the number of rounds and the threshold stay those of
  the search on all 93 columns, so read the test PR-AUC (it does not use the threshold).
- LightGBM also has a mode train with fixed values (`hyperparameters=lightgbm/fixed`): fit on train, the round with
  the best validation PR-AUC (every 25 rounds), the threshold on validation, test scored once. Its inputs are the
  readout columns of the feature configuration plus the node columns of both ends.

## Elliptic++

The real dataset: Bitcoin transactions labelled illicit or licit (Weber et al. 2019; Elmougy and Liu, KDD 2023,
github.com/git-disl/EllipticPlusPlus). The pipeline and the settings are those of HI-Small; the table "What differs"
lists every change and its reason.

```bash
python prepare_data.py dataset=elliptic     # needs the four raw files in data/elliptic/raw/ (below)
python run.py dataset=elliptic model=gin feature_config=c5
```

- Raw files: `txs_features.csv`, `txs_classes.csv`, `AddrTx_edgelist.csv`, `TxAddr_edgelist.csv`.
- The preparation writes `train/val/test_graph.pt` and `feature_meta.json` to `data/elliptic/`; the whole preparation
  takes about 10 minutes on a laptop (`notebooks/elliptic_data_preparation.ipynb` runs it and shows what it wrote).
- The modes tune and final are not set up for Elliptic++ (they expect a label on every edge).
- LightGBM without a graph: `python run.py -m dataset=elliptic model=lightgbm hyperparameters=lightgbm/fixed
  feature_config=c1,c3`. The values are fixed (`conf/hyperparameters/lightgbm/fixed.yaml`: the HI-Small search
  winner, 100 trees), nothing is searched. It sees the readout columns of the configuration (c1 = baseline, c3 =
  baseline + GFP) and is scored and weighted per transaction like the GNNs. `notebooks/lightgbm_elliptic_runs.ipynb`
  runs it and shows the metrics.

**The graph**

| | |
|---|---|
| Nodes | 697,242 wallets |
| Edges | 2,215,839: one per (input wallet, output wallet) pair of a transaction |
| Transactions | 173,356; illicit 2.5%, licit 20.2%, unknown 77.2% |
| Time | time steps 1-42 of the 49, about two weeks apart; no order inside a step |
| Split | steps 1-25 train, 26-33 validation, 34-42 test (60% and 80% of the 42 steps) |
| Labelled transactions (illicit) | train 24,058 (2,337) · validation 5,127 (1,088) · test 10,263 (951) |

**Which feature goes where**

| Block | Columns | Count |
|---|---|---|
| Baseline | the edge amount (total_BTC / edges of the transaction); total_BTC, fees, size; in_BTC and out_BTC min, max, mean, median, total. All as log1p | 14 |
| GFP | per wallet (sender and receiver, incoming and outgoing side): fan, degree, ratio, and average, sum, variance, skew, kurtosis of the amount (32); scatter-gather (3); temporal cycles (3); length-constrained cycles (3) | 41 |
| Not used | `in_txs_degree`, `out_txs_degree`, `num_input_addresses`, `num_output_addresses` and the 72 aggregate columns (topological); the 93 local columns (they include counts of inputs, outputs and linked transactions, and the papers do not say which columns); every wallet feature (lifetime totals: they contain the future) | |

**What differs from HI-Small**

| # | Change | Reason |
|---|---|---|
| 1 | One edge per (input wallet, output wallet) pair of a transaction | a Bitcoin transaction has several payers and receivers |
| 2 | 729 transactions of steps 1-42 are left out (429 licit, 300 unknown) | they have no wallets in the files |
| 3 | Edge amount = total_BTC / number of edges of the transaction, in BTC | the files do not say who paid whom |
| 4 | Edge time = the time step; split at the step boundaries 25 and 33 | no finer time exists |
| 5 | Edges of unknown transactions stay in the graph but are not in the loss or the metrics | 77% of transactions have no label |
| 6 | Baseline = 14 columns instead of 20, all as log1p | the HI-Small columns (hour, bank, payment format) do not exist; log1p is what HI-Small does to its amount |
| 7 | Node input = one column of ones instead of 6 account-type columns | no node feature without the future; ones is the placeholder of IBM's code (github.com/IBM/Multi-GNN) |
| 8 | GFP: one batch per time step instead of 128 edges | no order inside a step |
| 9 | GFP: every window = the edge's time step and the 3 before it, instead of 1 day (scatter-gather: 6 hours) | steps are two weeks apart: a 1-day window would see one step |
| 10 | GFP: statistics on the amount only, not on the timestamp | all edges of a step share one time |
| 11 | GFP: length-constrained cycles of length 5 instead of 6 | length 6 did not finish the first time step in 3 hours (8 threads); length 5 takes 5.4 minutes for it |
| 12 | Threshold, best epoch and the seven metrics are per transaction: its probability = the mean over its edges | the label belongs to the transaction, and a transaction is several edges (median 2, largest 22,545) |
| 13 | Loss: an edge has the weight 1 / (edges of its transaction), so every transaction counts once | in the train steps the largest 1% of transactions hold 73% of the labelled edges |
| 14 | Time steps 43-49 are left out (29,448 transactions, 169 of them illicit) | a dark market closed at step 43 and "this event causes all methods to perform poorly after the shutdown" (Weber et al. 2019, section 4); LightGBM trained on steps 1-29 caught none of the 169. HI-Small also leaves out its last days |

Everything else is the HI-Small setting: the model, the fixed architecture, c1..c7, the GFP feature groups, bins and
normalisation, the protocol.

**Limits**
- The equal split of the amount is an assumption.
- GFP has no time inside a step: temporal cycles exist only across steps (0.18% of edges).
- Results on HI-Small and Elliptic++ are not comparable: different data, graph construction and label source.
- Results are not comparable with Weber et al. or Elmougy and Liu either: they classify nodes of the transaction graph
  with 166 or 183 features and test on steps 35-49.
- The baseline leaves out the 93 local columns the Elliptic literature uses.
- Nothing is claimed about the time after the dark-market closure: steps 43-49 are not in the experiment. The cut
  was decided after a LightGBM test on all 49 steps; no GNN had been scored on a test step.

## Documents

- `RESULTS.md` — the test scores of every finished experiment, in percent.
- `CLAUDE.md` — the rules of this repository (naming, configuration, protocol, verification).
- `LICENSE` — MIT.
