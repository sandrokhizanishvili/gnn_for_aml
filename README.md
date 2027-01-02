# Graph neural networks for anti-money-laundering detection

Master thesis, Sapienza University of Rome.

**Question.** Do engineered graph features help graph neural networks (GNNs) find money laundering in a network of
bank transactions?

**Task.** Each transaction is an edge between two accounts, labelled laundering or not. The data are IBM AML HI-Small
(Altman et al., NeurIPS 2023), split by time 60 / 20 / 20 into train, validation and test. A second, real dataset,
Elliptic++ (Bitcoin), runs the same grid.

## What is compared

| Variable | Values |
|---|---|
| Dataset (`dataset`) | `hi_small` (default), `elliptic` |
| GNN operator (`model`) | `gin`, `pna`, `gat` (GATv2), `transformer`; all share one model template |
| Feature configuration (`feature_config`) | `c1`..`c7` (table below) |
| Node encoding (`node_encoding`) | `none`, `rwpe16` (random-walk positional encoding) |
| GFP sheet (`gfp_sheet`) | `default`, `tuned`: two settings of IBM's Graph Feature Preprocessor (GFP) |
| Reverse message passing, port numbers, ego IDs | three adaptations of Egressy et al. (AAAI 2024), off by default |
| Random rewiring, edge feature noise, node feature noise | three control runs that each break one input of the GNN, off by default |
| Hyperparameters | one fixed architecture, then one search strategy for every model |
| Baselines without a graph | LightGBM and an MLP on the same 93 inputs |

A feature configuration says which edge columns enter message passing and the final classifier (readout).
"Baseline" = the 20 original transaction columns; "GFP" = the 61 engineered graph features.

| Config | Message passing | Readout |
|---|---|---|
| c1 | none | baseline |
| c2 | baseline | baseline |
| c3 | none | baseline + GFP |
| c4 | baseline + GFP | baseline + GFP |
| c5 | baseline | baseline + GFP |
| c6 | baseline | GFP only |
| c7 | none | GFP only |

## Quick start

```bash
git clone https://github.com/sandrokhizanishvili/gnn_for_aml.git
cd gnn_for_aml
conda env create -f environment.yml
conda activate aml_thesis

python prepare_data.py                      # needs the raw files in data/raw/
python run.py mode=check                    # setup test
python run.py model=gin feature_config=c5   # one run
```

The result is in `outputs/train/gin/gin_mp-base_readout-full_dir-in/seed-42/results.json`.

- **Raw files:** `HI-Small_Trans.csv` and `HI-Small_accounts.csv` from the Kaggle dataset "IBM Transactions for Anti
  Money Laundering" (`step=later_days` also needs `HI-Small_Patterns.txt`).
- **Ready-made data:** Kaggle `sandrokhizanishvili/hi-small-gnn`, `hi-small-rwpe`, `hi-small-gfp-tuned`.
- **GFP needs IBM `snapml`.** Linux: `pip install snapml`, then `python prepare_data.py gfp.python=''`. Windows: it
  runs in WSL; set it up once with `python3 -m venv ~/gfp_env && ~/gfp_env/bin/pip install 'numpy<2' snapml`.
- Finished steps are skipped. The rebuilt files match the thesis data bit for bit.

## How runs work

- One command = one run: `python run.py` plus settings, e.g. `model=pna seed=43`.
- `-m` runs every combination: `-m model=gin,pna feature_config=c1,c2` = 4 runs.
- If a run stops, run the same command again: finished runs are skipped, stopped ones continue.

| `mode` | What it does |
|---|---|
| `train` (default) | trains the fixed architecture |
| `tune` | one search (an Optuna study) |
| `final` | retrains the winner of a search |
| `rescore` | a trained GNN scores the test rows without and with the days after the cutoff ("Later days") |
| `explain` | explanations of a trained model: SHAP values for LightGBM, GNNExplainer for a GNN ("Explanations") |
| `check` | setup test |

- Jobs can share a study with `worker=<n>`; never start the same worker number twice.
- To extend a finished study (e.g. from 10 trials to 100): delete its `recipe.json` and run the search again.

## Experiments

`GRID` stands for `model=gin,pna,gat,transformer feature_config=c1,c2,c3,c4,c5,c6,c7`.

**Fixed architecture**

| Experiment | Command | Output |
|---|---|---|
| Grid (28 runs) | `python run.py -m GRID` | `outputs/train/<model>/` |
| Grid on Elliptic++ | add `dataset=elliptic` | `outputs/elliptic/train/<model>/` |
| Grid, transductive setting | add `setting=transductive` | `outputs/train/<model>/*_transductive/` |
| Grid, transductive with the later days | add `setting=transductive later_days=true` | `outputs/train/<model>/*_transductive_later-days/` |
| Grid, the same with a random split of the transactions | add `setting=transductive later_days=true split=random_transactions` | `outputs/train/<model>/*_split-random-transactions/` |
| Grid, the same with every laundering attempt whole in one split | add `setting=transductive later_days=true split=random_attempts` | `outputs/train/<model>/*_split-random-attempts/` |
| Grid, the same with every community of accounts whole in one split | `python prepare_data.py step=communities` once (`data/communities.pt`), then add `setting=transductive later_days=true split=communities` | `outputs/train/<model>/*_split-communities/` |
| Random rewiring, edge feature noise, node feature noise (PNA and GIN on c2, 6 runs) | `python run.py -m model=pna,gin feature_config=c2 setting=transductive split=temporal random_rewiring=true`, then with `edge_feature_noise=true`, then with `node_feature_noise=true` instead | `outputs/train/<model>/*_rewired/`, `*_edge-noise/`, `*_node-noise/` |
| Grid, five seeds | add `seed=42,43,44,45,46` | `outputs/train/<model>/<run>/seed-<s>/` |
| Any transductive grid on Elliptic++ (not `split=random_attempts`) | add `dataset=elliptic`; once before: `python prepare_data.py dataset=elliptic step=later_days`, then `step=communities` | `outputs/elliptic/train/<model>/` |
| Node encoding (8 runs) | `python run.py -m model=gin,pna,gat,transformer feature_config=c4,c5 node_encoding=rwpe16` | `outputs/train/<model>/*_enc-rwpe16/` |
| Tuned GFP (8 runs) | the same with `gfp_sheet=tuned` instead | `outputs/train/<model>/*_gfp-tuned/` |
| Reverse message passing, port numbers, ego IDs (24 runs) | `python run.py -m model=gin,pna,gat,transformer feature_config=c2 paths.outputs=outputs/reverse_ports_ego`, then with `hyperparameters.port_numbers=true`, with `hyperparameters.ego_ids=true`, with `hyperparameters.reverse_mp=true`, with reverse and ports, with all three | `outputs/reverse_ports_ego/train/<model>/` |

**Search**

| Experiment | Command | Output |
|---|---|---|
| GNN search (8 studies, 4 workers each) | `python run.py -m tuning=gnn/search machine=leonardo` | `outputs/tuning/<model>/<run>/` |
| One GNN study, one worker | `python run.py tuning=gnn/search model=gin feature_config=c2` | same |
| Progress and checks of the GNN search | `python aggregate.py machine=leonardo` | `trials.csv`, `tuning_curves.png` |
| Retrain the GNN winners (40 jobs) | `python run.py -m tuning=gnn/final machine=leonardo` | `outputs/final/<model>/` |
| LightGBM: search, then the winner x 5 seeds | `python run.py -m tuning=lightgbm/search`, then `python run.py -m tuning=lightgbm/final` | `outputs/tuning/lightgbm/`, `outputs/final/lightgbm/` |
| MLP: the same | `tuning=mlp/search`, then `tuning=mlp/final` | `outputs/tuning/mlp/`, `outputs/final/mlp/` |

**LightGBM on fewer columns**

| Experiment | Command | Output |
|---|---|---|
| The winner on the baseline columns, then the GFP columns | `python run.py -m tuning=lightgbm/final feature_config=c1,c7 seed=42` | `outputs/final/lightgbm/lightgbm_readout-base/`, `lightgbm_readout-gfp/` |
| Fixed values, no search (Elliptic++) | `python run.py -m dataset=elliptic model=lightgbm hyperparameters=lightgbm/fixed feature_config=c1,c3` | `outputs/elliptic/train/lightgbm/` |
| The winner's values on the four splits x 5 seeds, all columns | `python run.py -m model=lightgbm hyperparameters=lightgbm/fixed hyperparameters.rounds=1000 feature_config=c3 split=temporal,random_transactions,random_attempts,communities seed=42,43,44,45,46` | `outputs/train/lightgbm/lightgbm_readout-full[_split-<split>]/` |

**Later days** (no training)

| Step | Command | Output |
|---|---|---|
| 1. Features of the transactions after the cutoff | `python prepare_data.py step=later_days` | `data/later_days.pt` |
| 2. The trained grid scores the test rows without and with them | `python run.py -m mode=rescore GRID` | `outputs/rescore/<model>/` |
| The same on Elliptic++ (time steps 43-49) | add `dataset=elliptic` to both commands | `data/elliptic/later_days.pt`, `outputs/elliptic/rescore/<model>/` |

**Explanations** (no training)

| Experiment | Command | Output |
|---|---|---|
| LightGBM on the baseline, GFP and both column sets | `python run.py -m tuning=lightgbm/final mode=explain feature_config=c1,c5,c7 seed=42` | `outputs/explanations/lightgbm/` |
| Inductive GNNs, without and with the later days in the test graph | `python run.py -m mode=explain model=pna,gin feature_config=c2,c4 later_days=false,true` | `outputs/explanations/<model>/` |
| Transductive GNNs, every split | `python run.py -m mode=explain model=pna,gin feature_config=c2,c4 setting=transductive later_days=true split=temporal,random_transactions,random_attempts,communities` | `outputs/explanations/<model>/` |
| Laundering and licit transactions, each for its own class, with two random starts of GNNExplainer | `python run.py -m mode=explain model=pna feature_config=c2 later_days=true explained=by_class explainer_start=0,1` | `outputs/explanations/pna/*_by-class[_start-1]/` |
| The four example transactions, with ten random starts of GNNExplainer | `python run.py -m mode=explain model=pna feature_config=c2 later_days=true 'explained=[4577068,4567816,4983265,4700132]' 'explainer_start=range(0,10)'` | `outputs/explanations/pna/*_examples[_start-<n>]/` |

## Where to run

| Machine | Use for | How |
|---|---|---|
| Laptop (default) | data preparation, LightGBM, the MLP final, `mode=check` | GPU if there is one, else CPU |
| Kaggle (`machine=kaggle`) | GNN runs, the MLP search | the notebooks below |
| Cineca Leonardo (`machine=leonardo`) | GNN search and final retrain | run the command on a login node; it submits the jobs |

GNN training needs a GPU.

**Kaggle.** Open a notebook in a GPU session with Internet on, add its input datasets, Run All. Then download
`/kaggle/working/outputs/` into `outputs/`. Kaggle loses its files between sessions: to continue a search, put its
`outputs/tuning/` back first. Every notebook needs `sandrokhizanishvili/hi-small-gnn` unless the table says otherwise.

**Cineca (Leonardo Booster).** Activate the environment, then run the commands of "Experiments" with
`machine=leonardo`. Each job gets one GPU for up to 24 h; a job cut by the limit is requeued and continues. Test the
setup first with `python run.py -m mode=check machine=leonardo`; what it prints must end with `OK`.

| Setting | Value |
|---|---|
| Data and outputs | `data/` and `outputs/` in the repository folder: type the commands there |
| Data kept elsewhere | add `paths.data=<folder>` |
| Project account | your default; for another, `export ACCOUNT=<account>` in `~/.bashrc` |
| Fewer jobs at once | `hydra.launcher.array_parallelism=<n>` |
| Fewer workers per study | `worker=0` or `worker=0,1` |
| What a job printed | `outputs/logs/<timestamp>/jobs/<job>/<job>_0_log.out` (errors: `_log.err`) |

Bring results back, from the repository folder:
```bash
tar -czf results_small.tar.gz --exclude='*.pt' --exclude='predictions.csv' --exclude='logs' outputs
tar -czf results_predictions.tar.gz $(find outputs/final -name predictions.csv)
```

## Notebooks

A notebook runs commands or shows results; it holds no pipeline logic. All are in `notebooks/`; `notebooks/README.md` says
what each one holds and what it is for.

**Kaggle GPU runs**

| Notebook | What it runs | Notes |
|---|---|---|
| `gnn_fixed_architecture_runs.ipynb` | one operator (`MODEL`) on c1..c7 | |
| `gnn_fixed_architecture_elliptic_runs.ipynb` | the same on Elliptic++ | input: a dataset with the files of `data/elliptic/` (name in `conf/dataset/elliptic.yaml`) |
| `gnn_transductive_runs.ipynb` | the same with `setting=transductive`; `LATER_DAYS` adds `later_days=true`, `SPLIT` sets `split` | records the time per epoch and the GPU memory; also needs `hi-small-later-days` |
| `gnn_rewiring_noise_runs.ipynb` | PNA and GIN on c2, transductive, three control runs each: random rewiring, edge feature noise, node feature noise | |
| `gnn_parameter_matched_runs.ipynb` | the same with a larger `hidden` (GIN, GATv2 304; Transformer 236), so the operator has PNA's parameter count within 4.1% | its `results_small.zip` adds `_h-<hidden>` to the run folders; the runs keep the fixed-architecture names |
| `gnn_node_encoding_runs.ipynb` | four operators on c4, c5 with `node_encoding=rwpe16` | also needs `hi-small-rwpe` |
| `gnn_tuned_gfp_runs.ipynb` | four operators on c4, c5 with `gfp_sheet=tuned` | also needs `hi-small-gfp-tuned` |
| `gnn_reverse_ports_ego_runs.ipynb` | one operator (`MODEL`) on c2, six runs: fixed architecture, each adaptation alone, reverse + ports, all three | writes to `outputs/reverse_ports_ego/`; records the GPU memory |
| `gnn_rescore_runs.ipynb` | `mode=rescore` for the grid: the test rows without and with the later days | also needs `hi-small-later-days` and `hi-small-grid-models` (the `best.pt` and `results.json` of the grid runs) |
| `explanations_runs.ipynb` | `mode=explain` for LightGBM and the trained PNA and GIN on c2 and c4, every setting (`MODEL`) | also needs `hi-small-later-days`, `hi-small-communities` and a dataset of the trained models (`MODELS`) |
| `explanations_first_last_runs.ipynb` | GNNExplainer for the first and the last transaction of 13 laundering attempts, PNA c2, four settings, five seeds | also needs `hi-small-later-days`, `hi-small-communities` and the five-seed c2 models |
| `mlp_runs.ipynb` | the MLP search, then its final | |

The notebooks of runs made without the speed settings pass the old values (`SPEED`), so a rerun repeats them.

**Laptop**

| Notebook | What it shows |
|---|---|
| `EDA.ipynb` | the HI-Small transaction graph: size, self-loops, degrees |
| `EDA_elliptic.ipynb` | the Elliptic++ wallet graph: steps, size, labels, degrees, split |
| `elliptic_data_preparation.ipynb` | the Elliptic++ data preparation command and what it writes |
| `gnn_fixed_architecture_results.ipynb` | tables and plots of the downloaded grid runs |
| `lightgbm_feature_sets_runs.ipynb` | the LightGBM winner on the baseline columns, the GFP columns, both |
| `lightgbm_elliptic_runs.ipynb` | LightGBM on Elliptic++ and its metrics |
| `lightgbm_splits_runs.ipynb` | LightGBM on the four HI-Small splits, 5 seeds, and its metrics |
| `lone_and_chain_scores_elliptic.ipynb` | test scores of lone illicit transactions and of illicit chains, every Elliptic++ GNN run |
| `first_last_inductive_transductive.ipynb` | test PR-AUC of the first and last transaction of a laundering attempt, inductive and transductive runs on c2 |
| `explanations_results.ipynb` | every explanation: the SHAP values of the three LightGBM models, the GNNExplainer weights of PNA and GIN in every HI-Small setting, first against last transaction of an attempt |
| `explanations_first_last.ipynb` | the first and the last transaction of 13 laundering attempts: GNNExplainer for PNA c2 in four settings, SHAP for LightGBM |
| `later_days_results.ipynb` | the later days. A, inductive: the trained grid scored without and with them. B, transductive: PNA and GIN (c2) trained without and with them, detection per typology |
| `random_split_results.ipynb` | scores of the random-split grid; scores against the attempt's transactions in training |
| `recall_at_k_results.ipynb` | test Recall@K (K = 0.1% to 5% of the test rows) of the four operators on c2 and c4 in the seven HI-Small settings, from the saved `predictions.csv` |
| `community_split.ipynb` | the communities of accounts and the split built from them: sizes, the three splits, transactions between splits, laundering attempts, the four splits side by side, Louvain against Leiden (needs `igraph`, `leidenalg`) |

`thesis_figures.mplstyle` is the matplotlib style of every thesis figure. `explanation_pictures.py` draws the GNNExplainer
pictures of `explanations_results.ipynb` and `explanations_first_last.ipynb`.

## Outputs

| Folder | Contents |
|---|---|
| `outputs/train/<model>/<run>/seed-<s>/` | `results.json`, `history.csv`, `curves.png`, `predictions.csv`, `best.pt`, `config.yaml` |
| `outputs/tuning/<model>/<run>/` | `study.log`, `trials.csv`, `tuning_curves.png`, `recipe.json`; GNN and MLP: `t<number>/history.csv` per trial |
| `outputs/final/<model>/<run>/seed-<s>/` | as in `train/`, with `final.pt` (LightGBM: `final.txt`) |
| `outputs/final/<model>/<run>/` | `batch_summary_final.csv`, `seed_summary_final.csv` |
| `outputs/rescore/<model>/<run>/seed-<s>/` | `results.json`, `predictions.csv` (per test edge: `prob`, `prob_later_days`), `config.yaml` |
| `outputs/explanations/<model>/<run>/seed-<s>/` | `rows.csv` (the explained transactions), `results.json`; LightGBM: `shap_columns.npz`; GNN: `edge_weights.csv` |
| `outputs/logs/<timestamp>/` | overrides of one launch; on Cineca also the job logs |

- **Run name:** `<model>_mp-<mp>_readout-<readout>_dir-in`. Added when used: `_enc-rwpe16`, `_gfp-tuned`, `_ports`,
  `_ego`, `_transductive`, `_later-days`, `_split-random-transactions`, `_rewired`, `_edge-noise`, `_node-noise`; reverse message passing turns `_dir-in` into `_dir-both`. LightGBM and MLP:
  `<model>_readout-<readout>`, with `_split-<split>` for LightGBM on another split.
- **`results.json`:** seven metrics on train, validation and test (F1, precision, recall, PR-AUC, ROC-AUC, precision
  and recall in the top 5%), the threshold, the best epoch and the hyperparameters. In `rescore/`: the test metrics
  without the later days, with them, and those saved by the training run.
- **`recipe.json`:** the frozen winner of a search: its values, best epoch (LightGBM: round) and validation
  threshold. Written when the last trial ends.
- **`trials.csv`:** one row per trial, pruned ones included: values, state, score, best epoch, threshold, metrics.
- A GNN trial scores validation only (scoring the train rows takes about a third of an epoch);
  `hyperparameters.search.score_train=true` turns it on.
- Elliptic++ runs have the same folders under `outputs/elliptic/`; a row of their `predictions.csv` is a transaction.

## Evaluation protocol

**All runs**
- The best epoch is the one with the best validation PR-AUC.
- The decision threshold is the one with the best F1 on validation.
- The test set is scored once, with that epoch and threshold. Searches never load the test set.

**Fixed architecture** (`conf/hyperparameters/gnn/fixed.yaml`)

| Setting | Value |
|---|---|
| Layers, hidden size, dropout | 2, 128, 0.3 |
| Neighbours sampled, batch size | [100, 100], 8,192 edges |
| Training | Adam, learning rate 1e-3 with cosine decay, 20 epochs, positive-class weight 8 |
| Parameters shared by all configs of one operator | GIN 67,587 · GATv2 67,585 · PNA 427,265 · Transformer 133,121 |

**Inductive and transductive setting** (`setting`, default `inductive`)

| Edges in message passing | `inductive` | `transductive` | `transductive`, `later_days=true` |
|---|---|---|---|
| Training | the train edges | all edges | all edges + the later days |
| Validation | the train and validation edges | all edges | all edges + the later days |
| Test | all edges | all edges | all edges + the later days |

- The scored edges and the loss are the same 60 / 20 / 20 split by time in every setting. Labels are never model
  inputs.
  The later days (11-18 Sep, `data/later_days.pt`) are never scored.
- `setting=transductive` runs a GNN in mode train or explain, without a node encoding. Its graphs are built in
  memory.
  `later_days=true` needs `setting=transductive`.

**Other splits** (`split`, default `temporal`; every other value needs `setting=transductive`)

| | `split=temporal` | `split=random_transactions` | `split=random_attempts` | `split=communities` |
|---|---|---|---|---|
| Scored edges per split | 60 / 20 / 20 by time | 60 / 20 / 20 at random, laundering and licit edges divided apart | the same, then every laundering attempt goes whole to one split: 60 / 20 / 20 of the attempts of each typology | every community of accounts goes whole to one split; an edge is scored in the split of its sender: 57 / 21 / 22 |
| Laundering rate, train / validation / test | 0.075% / 0.107% / 0.113% | 0.089% in each | 0.085% / 0.098% / 0.093% | 0.091% / 0.101% / 0.071% |
| Attempts with two or more transactions kept whole in one split | 152 of 305 | 50 of 305 | all 305 | 148 of 305 |
| Graph, features, later days | | the same; a later edge is never scored | the same | the same |

- One fixed random split for every run. Its unit is the transaction, or with `random_attempts` the laundering
  attempt of the patterns file (363 attempts before the cutoff, 2,554 of the 4,522 laundering transactions; the
  other 1,968 belong to no attempt and are divided one by one).
- The scores of `random_transactions` are optimistic on purpose: transactions of one laundering attempt fall into
  different splits, and the two bank-risk columns keep the labels of the first 60% of rows by time.
  `random_attempts` removes the first cause only. Neither is comparable like for like with the temporal runs.
- `split=communities`: the communities are those of the Louvain method (Blondel et al. 2008) on the accounts, two
  accounts tied by their number of transactions before the cutoff (`prepare_data.py step=communities`, once; every run
  reads `data/communities.pt`). In a fixed random order the communities fill train, then validation, then test. An
  account sends all its transactions in one split. 4% of the transactions link accounts of two splits, among them a
  quarter of the laundering ones; the laundering rate differs between the splits.

**Random rewiring and feature noise** (`random_rewiring`, `edge_feature_noise`, `node_feature_noise`, default `false`)

Three control runs. Each breaks one input of the GNN and trains it from scratch; the rest of the run is unchanged.

| Switch | What is broken | What stays real |
|---|---|---|
| `random_rewiring=true` | who an account's partners are | edge features, account features, labels, the number of partners of an account |
| `edge_feature_noise=true` | the edge columns, in message passing and at the readout | connections, account features |
| `node_feature_noise=true` | the 6 account-type columns | connections, edge features |

- **Rewiring.** The receivers are shuffled among the (sender, receiver) pairs of the whole graph. An account that pays
  10 accounts still pays 10 accounts, but random ones; all transactions of a pair move together to the new receiver.
  Payments of an account to itself stay. A transaction keeps its sender, features and label.
- **Noise.** Standard normal values. An edge has the same noise in message passing and at the readout.
- One fixed shuffle and one fixed noise draw for every run.
- A GNN in mode train, without the later days or a node encoding; any setting and split.
- The GFP columns are computed on the real graph: a rewired run that uses them still sees the real connections
  through them. The planned runs use c2, which has no GFP columns.

| Whole graph | Real | Rewired |
|---|---|---|
| Transactions from an account to itself | 590,819 | 590,979 |
| Distinct (sender, receiver) pairs | 1,015,069 | 1,014,102 |
| Accounts with another number of receivers / of senders than before | | 22 / 746 of 515,070 |
| Transactions between two accounts that kept their real receiver | | 0.0002% |

- A few random receivers fall on an account the sender already pays, or on the sender itself: the reason for the
  small differences in the table.
- Shuffling the receivers per transaction instead (every transaction its own random receiver) gives an account many
  more partners: a training batch then holds four times more edges and does not fit a 15 GB GPU.

**Speed settings** (on by default in mode train, rescore and explain)

| Setting | What it does |
|---|---|
| `hyperparameters.num_workers=4` | four processes sample the neighbours |
| `hyperparameters.mixed_precision=true` | the forward pass runs in 16-bit numbers; weights and loss stay 32-bit |

- These grids finished before this default and ran with `hyperparameters.num_workers=0
  hyperparameters.mixed_precision=false`: fixed architecture, Elliptic++, parameter-matched, node encoding, tuned
  GFP. Add the two settings to repeat one of them exactly.
- The search and `mode=explain` run in 32-bit. So does Elliptic++: add `hyperparameters.mixed_precision=false`
  ("Elliptic++", "What differs", row 20).

**Later days** (`prepare_data.py step=later_days`, `mode=rescore`)

The data are cut on 11 Sep. The 8 later days hold 1,108 transactions, 655 of them laundering, which complete
laundering attempts that started earlier: of the 73 attempts (two or more transactions) that start in the test
window, 64 end in those days. The later days are put back as neighbours only; nothing is trained again.

| | Every other run | `mode=rescore` |
|---|---|---|
| Edges in message passing, test | the 5,077,237 edges before the cutoff | the same + the 1,108 later edges |
| Edges scored | the test rows | the same test rows |
| Model | trained in the run | the `best.pt` of the mode train run with the same options |

- **Features.** The 81 edge columns of the later transactions are computed exactly as for the earlier ones: the same
  GFP settings in one stream over all days, the bank risk and the normalisation of the train rows. The step checks
  that its rows before the cutoff equal `test_graph.pt` and saves only the later rows.
- **Rescore.** The test rows are scored twice with the same settings, without and with the later days, so the
  difference is the later days alone.
- **LightGBM is not scored again.** Its 93 columns look back in time, so later days cannot change a test score.

**Explanations** (`mode=explain`, `pipeline/explain.py`)

Library methods only. Every model is explained on the same transactions: the test transactions of the laundering
attempts of two or more transactions. Each model runs on the graph of its options; a trained inductive GNN also with the
later days in its test graph (`later_days=true`).

| Model | Method | What it gives |
|---|---|---|
| LightGBM | SHAP values (TreeSHAP, `shap.TreeExplainer`) | one value per column and transaction, in log-odds; the values and the base value add up to the score |
| GNN | GNNExplainer (`torch_geometric.explain`, 100 epochs, one mask value per edge) | one weight between 0 and 1 per neighbour edge of the sampled neighbourhood, with its kind (same attempt, other laundering, licit) and its distance (one or two steps) |

- The same rule picks the explained transactions in every split.
- `explained=by_class` (a GNN) explains every laundering test transaction and as many random licit ones, each for its own
  class. For LightGBM, `shap_by_class.npz` holds the SHAP values of the same transactions.
- `explained=[<edge ids>]` (a GNN) explains only the listed test transactions: with `explainer_start=range(0,10)` it gives
  the ten runs behind the example pictures, which show the mean weight of each neighbour.
- `explainer_start=<n>` changes only the random start of GNNExplainer's mask: the same transactions explained again, to
  see whether the weights are stable.
- No explainer says which columns a GNN uses: PyTorch Geometric documents explanations for edges and node features, and
  the transaction columns are edge features. That question is left to the training runs (feature configurations, random
  rewiring, feature noise).

**Reverse message passing, port numbers, ego IDs** (Egressy et al., AAAI 2024; switches in `fixed.yaml`)

| Switch | What it adds |
|---|---|
| `hyperparameters.reverse_mp` | a second convolution per layer over the outgoing edges, with its own weights, averaged with the first; up to 100 incoming and 100 outgoing edges are sampled per node and hop |
| `hyperparameters.port_numbers` | two edge columns: each account numbers its counterparties by first transaction; computed per snapshot, standardised on the train snapshot |
| `hyperparameters.ego_ids` | one node column: 1 for the two accounts of every seed edge of the batch |

- Each piece follows the authors' code (github.com/IBM/Multi-GNN); the rest stays the fixed architecture.
- Reverse message passing doubles the convolution weights, so the shared parameter counts above do not apply to it.

**Search, the same for every model** (`conf/hyperparameters/search.yaml`)

| Setting | Value |
|---|---|
| Sampler | Optuna TPE (seed 42, multivariate), TPE starts once 5 trials of the search have finished |
| Pruner | Hyperband, reduction factor 3, 3 brackets; no early stopping |
| Budget | 100 trials per study |
| A full trial | GNN and MLP: 100 epochs at a constant learning rate; LightGBM: 1,000 rounds. Pruner checks at 4, 12, 36 epochs / 40, 120, 360 rounds |
| Score of a trial | its best validation PR-AUC, one training seed (42) |
| Start trial | GNN: the fixed architecture; MLP: a hand-picked point. Never pruned |
| Final | the winner is retrained on train + validation for its best epoch / round, seeds 42-46; the threshold stays the one of the search; test scored once per seed |

- Studies: LightGBM, MLP, and each GNN operator on c2 and on c4 (8 GNN studies).
- A trial that runs out of GPU memory or diverges cannot win.
- Search spaces: `conf/hyperparameters/<model>/space.yaml`; a GNN operator's own parameters are the `space:` block of
  `conf/model/<operator>.yaml`.

**LightGBM and MLP baselines**
- Inputs: the 93 columns the GNN classifier sees (81 edge columns + 6 + 6 account-type columns).
- The LightGBM final also runs on fewer columns: `feature_config=c1` keeps the 20 baseline columns, `c7` the 61 GFP
  columns, each with the 12 account-type columns. Values, rounds and threshold stay those of the search on all 93
  columns, so read the test PR-AUC (it does not use the threshold).
- LightGBM also has a mode train with fixed values (`hyperparameters=lightgbm/fixed`): fit on train, the round with
  the best validation PR-AUC, the threshold on validation, test scored once. This mode also takes
  `split=random_transactions`, `random_attempts` or `communities`: the scored rows of each split are those of the
  GNN runs on that split. LightGBM has no message passing, so it needs no `setting`.

## Elliptic++

The real dataset: Bitcoin transactions labelled illicit or licit (Weber et al. 2019; Elmougy and Liu, KDD 2023,
github.com/git-disl/EllipticPlusPlus). The pipeline and settings are those of HI-Small; "What differs" lists every
change and its reason.

```bash
python prepare_data.py dataset=elliptic     # needs the four raw files in data/elliptic/raw/
python run.py dataset=elliptic model=gin feature_config=c5
```

- Raw files: `txs_features.csv`, `txs_classes.csv`, `AddrTx_edgelist.csv`, `TxAddr_edgelist.csv`.
- The preparation takes about 10 minutes on a laptop and writes the three graph files and `feature_meta.json` to
  `data/elliptic/`.
- The GNN search and the retrain of its winners run on Elliptic++ too: add `dataset=elliptic` to the commands of
  "Search". The retrain trains on the labelled transactions of train and validation (row 5 below). The LightGBM and
  MLP searches were not run on Elliptic++.
- `mode=explain` and `split=random_attempts` are not set up for Elliptic++ (the data have no laundering attempts or
  typologies).
- LightGBM runs with fixed values (the HI-Small winner, 100 trees), scored and weighted per transaction like the GNNs.

**Every experiment, five seeds, on Cineca** (140 jobs per line; `data/elliptic/` must hold the three graph files,
`feature_meta.json`, `later_days.pt` and `communities.pt`)

```bash
GRID="dataset=elliptic machine=leonardo hyperparameters.mixed_precision=false model=gin,pna,gat,transformer feature_config=c1,c2,c3,c4,c5,c6,c7 seed=42,43,44,45,46"
python run.py -m $GRID                                                                 # inductive
python run.py -m $GRID setting=transductive                                            # transductive
python run.py -m $GRID setting=transductive later_days=true                            # + time steps 43-49
python run.py -m $GRID setting=transductive later_days=true split=random_transactions
python run.py -m $GRID setting=transductive later_days=true split=communities
python run.py -m $GRID mode=rescore                                                    # after the inductive line has finished
```

**The graph**

| | |
|---|---|
| Nodes | 697,242 wallets |
| Edges | 2,215,839: one per (input wallet, output wallet) pair of a transaction |
| Transactions | 173,356; illicit 2.5%, licit 20.2%, unknown 77.2% |
| Time | time steps 1-42 of the 49, about two weeks apart; no order inside a step |
| Split | steps 1-25 train, 26-33 validation, 34-42 test |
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

| 15 | The later days are time steps 43-49 (653,125 edges, 125,700 new wallets), as neighbours only | they are the data after the cutoff (row 14); their features come from one GFP stream over all 49 steps |
| 16 | `split=random_transactions` and `split=communities` divide transactions, not edges | a transaction is several edges with one label |
| 17 | The sizes of these splits are those of the temporal split: 61 / 13 / 26% of the labelled transactions | the HI-Small rule; steps 1-25 / 26-33 / 34-42 do not hold 60 / 20 / 20 of them |
| 18 | `split=communities`: a transaction is scored in the split of the sender of its first edge, and a community counts by the labelled transactions it sends | a transaction has several paying wallets, and 77% of transactions are never scored |
| 19 | No `split=random_attempts` and no `mode=explain` | the files have no laundering attempts or typologies, only one label per transaction |
| 20 | Runs in 32-bit: `hyperparameters.mixed_precision=false` | two GFP count columns reach 326,146 (HI-Small: no input above 24), and a 16-bit number holds at most 65,504: with mixed precision every operator on c4 gave non-finite predictions in the first epoch |

Everything else is the HI-Small setting: the model, the fixed architecture, c1..c7, the GFP feature groups, bins and
normalisation, the protocol, the inductive and transductive settings.

**Limits**
- The equal split of the amount is an assumption.
- GFP has no time inside a step: temporal cycles exist only across steps (0.18% of edges).
- Results on HI-Small and Elliptic++ are not comparable: different data, graph construction and label source.
- Results are not comparable with Weber et al. or Elmougy and Liu either: they classify nodes of the transaction graph
  with 166 or 183 features and test on steps 35-49.
- The baseline leaves out the 93 local columns the Elliptic literature uses.
- Nothing is claimed about the time after the dark-market closure. The cut at step 42 was decided after a LightGBM
  test on all 49 steps; no GNN had been scored on a test step.

## Repository structure

```
prepare_data.py          raw files -> data/
run.py                   one run (mode train | tune | final | rescore | explain | check)
aggregate.py             progress, checks and summaries of a GNN search
environment.yml          conda environment
conf/
  config.yaml            defaults of one run
  prepare_data.yaml      data preparation settings
  fx_rates.csv           frozen USD exchange rates
  dataset/               hi_small.yaml (default), elliptic.yaml: where a dataset's files and runs are
  model/                 gin.yaml, pna.yaml, gat.yaml, transformer.yaml (each with its own search parameters),
                         gps.yaml (GraphGPS side test), lightgbm.yaml, mlp.yaml
  feature_config/        c1.yaml .. c7.yaml: which edge columns enter message passing and the readout
  hyperparameters/
    search.yaml          the search strategy every model shares
    gnn/                 fixed.yaml (the fixed architecture), space.yaml (the search space)
    lightgbm/            space.yaml (settings + search space), fixed.yaml (the search winner, 100 trees)
    mlp/                 space.yaml (settings + search space)
  machine/               local.yaml, kaggle.yaml, leonardo.yaml (Cineca paths + SLURM launcher)
  tuning/                saved commands, per model: gnn/, lightgbm/, mlp/, each with search.yaml and final.yaml
pipeline/
  data.py                load the graphs, encodings, the 93-column matrix, the later days
  gfp.py                 GFP features (snapml stream) and their normalisation
  metrics.py             threshold sweep, the seven metrics
  results.py             output files: results.json, predictions.csv, curves.png
  tune.py                the search every model shares (Optuna study, trial loop)
  explain.py             explanations of a trained model: SHAP values (LightGBM), GNNExplainer (GNN)
  gnn/                   model.py (the template; only the convolution differs), train.py, tune.py
  lightgbm/              model.py, train.py, tune.py
  mlp/                   model.py, train.py, tune.py
notebooks/               see "Notebooks"
data/                    not versioned: raw/, the graph files, rwpe/, gfp_variants/, later_days.pt, communities.pt, elliptic/
outputs/                 not versioned: see "Outputs"
```

## Documents

- `RESULTS.md` — the test scores of every finished experiment, in percent.
- `CLAUDE.md` — the rules of this repository (naming, configuration, protocol, verification).
- `LICENSE` — MIT.
