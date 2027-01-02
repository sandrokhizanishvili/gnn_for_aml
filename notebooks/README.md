# Notebooks

A notebook either runs commands of `prepare_data.py` / `run.py`, or reads their outputs and shows results. No
pipeline code lives here. Kaggle notebooks need a GPU; the others run on a laptop from `data/` and `outputs/`.

## The data

| Notebook | What it holds | What it is for |
|---|---|---|
| `EDA.ipynb` | HI-Small: transactions per day around the cutoff, graph size, self-loops, degrees, hubs, the split, the random-walk encodings | knowing the data; two thesis figures |
| `EDA_elliptic.ipynb` | Elliptic++: transactions per time step, graph size, labels, amounts, degrees, the split | knowing the second dataset |
| `elliptic_data_preparation.ipynb` | the one command that builds the Elliptic++ graphs | making `data/elliptic/` |
| `gfp_checks.ipynb` | small tests of the GFP library: the pattern sizes each feature counts, the ratio, batches against one call, cycle length 6 against 10, how long the laundering attempts last | the facts behind the GFP section of the thesis (needs WSL with snapml) |

## Training runs on Kaggle

| Notebook | What it runs | What it is for |
|---|---|---|
| `gnn_fixed_architecture_runs.ipynb` | one GNN operator (`MODEL`) on the seven feature configurations c1..c7 | the main GNN grid (RESULTS.md section 2) |
| `gnn_parameter_matched_runs.ipynb` | the same grid with a larger hidden size for GIN, GATv2, Transformer | a fair comparison with PNA at the same model size (section 3) |
| `gnn_node_encoding_runs.ipynb` | four operators on c4, c5 with random-walk node columns | does a node encoding help (section 4) |
| `gnn_tuned_gfp_runs.ipynb` | four operators on c4, c5 with the tuned GFP columns | do tuned graph features help (section 4) |
| `gnn_reverse_ports_ego_runs.ipynb` | one operator on c2 with reverse message passing, port numbers, ego IDs | do these three additions help (section 5) |
| `gnn_transductive_runs.ipynb` | the grid in the transductive setting; switches for the later days and the random split | sections 9 and 11, and the random-split runs |
| `gnn_rewiring_noise_runs.ipynb` | PNA and GIN on c2, transductive: random rewiring, edge feature noise, node feature noise | does a GNN use the connections, the edge features or the account features |
| `gnn_fixed_architecture_elliptic_runs.ipynb` | the GNN grid on Elliptic++ | the second dataset (section 8) |
| `mlp_runs.ipynb` | the MLP search, then its final run | the MLP baseline (section 1) |

## Runs on Kaggle with trained models (nothing is trained)

| Notebook | What it runs | What it is for |
|---|---|---|
| `gnn_rescore_runs.ipynb` | the trained grid scores the test set without and with the later days | section 10 |

## Laptop runs

| Notebook | What it runs | What it is for |
|---|---|---|
| `lightgbm_feature_sets_runs.ipynb` | the LightGBM winner on the baseline columns, the GFP columns, both | how much the graph features add (section 1) |
| `lightgbm_elliptic_runs.ipynb` | LightGBM on Elliptic++ | the baseline of the second dataset (section 8) |
| `lightgbm_splits_runs.ipynb` | LightGBM on the temporal, the two random and the community split of HI-Small, 5 seeds | what a model without a graph scores on the splits of the GNNs |

## Results

| Notebook | What it shows | What it is for |
|---|---|---|
| `gnn_fixed_architecture_results.ipynb` | one table per operator of the downloaded grid runs, the training curves | reading the grid; the thesis figure `res_grid_pr_auc.pdf` |
| `first_last_inductive_transductive.ipynb` | test PR-AUC of the first and last transaction of laundering attempts, inductive against transductive | how well the GNNs catch the start and the end of an attempt, and whether the transductive setting changes it |
| `later_days_results.ipynb` | A: the trained grid without and with the later days in the test graph. B: PNA and GIN trained without and with them. Scores per typology | do the days after the cutoff help (sections 10 and 11) |
| `random_split_results.ipynb` | scores of the random-split grid; scores against the attempt's transactions in training | what changes when an attempt's other transactions are in training (scores optimistic on purpose) |
| `lone_and_chain_scores_elliptic.ipynb` | test scores of lone illicit transactions and of illicit chains | does the Elliptic++ grid catch chains better than lone transactions |
| `recall_at_k_results.ipynb` | test Recall@K (K = 0.1%, 0.5%, 1%, 5% of the test rows) of PNA, GIN, GATv2, Transformer on c2 and c4 in the seven HI-Small settings, from the saved `predictions.csv`; writes `outputs/recall_at_k.csv` | recall at a fixed share of flagged transactions, for comparing the settings |

## Explanations

| Notebook | Where | What it does |
|---|---|---|
| `explanations_runs.ipynb` | Kaggle | runs `mode=explain`: SHAP values for the three LightGBM models, GNNExplainer for the trained PNA and GIN on c2 and c4 in every setting. Nothing is trained |
| `explanations_results.ipynb` | laptop | every explanation table and picture: which columns drive the LightGBM score, which neighbour transactions matter to the GNNs, first against last transaction of an attempt |
| `explanations_first_last_runs.ipynb` | Kaggle | GNNExplainer for the first and the last transaction of 13 laundering attempts: PNA c2, four settings, five seeds, two random starts |
| `explanations_first_last.ipynb` | laptop | for each of the 13 attempts: its graph, the GNNExplainer pictures in every setting and the SHAP waterfalls of LightGBM (section 20) |

## Other files

| File | What it is |
|---|---|
| `explanation_pictures.py` | the GNNExplainer picture, used by `explanations_results` and `explanations_first_last` |
| `thesis_figures.mplstyle` | the matplotlib style of every thesis figure |
