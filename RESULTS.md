# Results

Test scores of every finished experiment in this repository. Data: IBM AML HI-Small, split in time 60 / 20 / 20
(sections 1 to 7 and 9); Elliptic++ in section 8.

How to read the tables:
- Every score is in percent, on the test split (61.3 means 0.613).
- F1, precision and recall use the threshold chosen on validation. PR-AUC needs no threshold.
- Every GNN run is one run with seed 42. Two runs of the same model can differ by about 2 points, so smaller
  differences are not conclusive.
- GNN runs use the fixed architecture (README, "Evaluation protocol"). The GNN search has not run yet.
- Each number comes from the `results.json` of its run, in the folder named under the heading. Differences in the
  text are computed before rounding.

## 1. Baselines without a graph

`outputs/final/lightgbm/`, `outputs/final/mlp/`. LightGBM and an MLP on the 93 input columns. Each was searched
(100 trials), and the winner was retrained on train + validation with five seeds (42–46). Mean ± standard deviation.

| Model | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| LightGBM | 50.6 ± 0.7 | 53.1 ± 1.8 | 48.3 ± 0.6 | 49.8 ± 0.5 |
| MLP | 49.3 ± 2.2 | 55.2 ± 7.2 | 45.0 ± 1.3 | 46.3 ± 0.1 |

These two models were tuned and the GNNs below were not, so the comparison is not like for like.

**LightGBM on fewer columns.** `outputs/final/lightgbm/lightgbm_readout-<columns>/`, run in
`notebooks/lightgbm_feature_sets_runs.ipynb`. The same winner, retrained the same way (990 trees, train + validation),
seed 42; only the input columns change. Each set also has the 12 account-type columns.

| Columns | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| Baseline (20) | 41.2 | 44.8 | 51.5 | 39.7 |
| GFP (61) | 26.8 | 35.8 | 41.3 | 31.6 |
| Baseline + GFP (81) | 50.4 | 51.3 | 54.8 | 48.3 |

- Main metric: PR-AUC. F1, precision and recall use the threshold of the search on all columns.
- Both sets together are 9.2 points of PR-AUC above the baseline columns alone and 23.6 above the GFP columns alone.
- The winner was searched on all columns, so the two smaller sets may be slightly disadvantaged.

## 2. Fixed-architecture grid

`outputs/train/<model>/`. Four operators × seven feature configurations, 28 runs. "Base" = the 20 transaction
columns, "GFP" = the engineered graph features.

Test PR-AUC:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 33.7 | 32.8 | 34.1 | 38.8 |
| c2 | base | base | 41.8 | 39.5 | 54.8 | 58.0 |
| c3 | none | base + GFP | 44.3 | 42.0 | 41.4 | 47.8 |
| c4 | base + GFP | base + GFP | 49.2 | 45.7 | 57.6 | 58.4 |
| c5 | base | base + GFP | 47.7 | 44.4 | 55.3 | 57.4 |
| c6 | base | GFP | 39.9 | 31.9 | 50.6 | 54.8 |
| c7 | none | GFP | 20.4 | 11.7 | 13.2 | 30.6 |

- c4 is the best configuration for every operator.
- PNA is the best operator in every configuration. The Transformer is within 1 point of it on c4.
- Adding GFP to c2 (c4 against c2) gives GIN +7.4, GATv2 +6.2, Transformer +2.9, PNA +0.4. The GFP features help the
  weaker operators and do not change PNA.
- GFP alone (c7) is the worst configuration for every operator.

All four metrics:

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 37.0 | 42.0 | 33.1 | 33.7 |
| c1 | GATv2 | 38.6 | 51.2 | 31.1 | 32.8 |
| c1 | Transformer | 35.7 | 35.7 | 35.8 | 34.1 |
| c1 | PNA | 44.4 | 57.8 | 36.0 | 38.8 |
| c2 | GIN | 47.4 | 73.2 | 35.1 | 41.8 |
| c2 | GATv2 | 42.4 | 51.8 | 35.9 | 39.5 |
| c2 | Transformer | 58.7 | 82.3 | 45.6 | 54.8 |
| c2 | PNA | 61.4 | 81.1 | 49.4 | 58.0 |
| c3 | GIN | 48.2 | 67.5 | 37.4 | 44.3 |
| c3 | GATv2 | 46.7 | 59.4 | 38.4 | 42.0 |
| c3 | Transformer | 45.0 | 52.6 | 39.3 | 41.4 |
| c3 | PNA | 51.7 | 70.8 | 40.8 | 47.8 |
| c4 | GIN | 53.0 | 75.5 | 40.8 | 49.2 |
| c4 | GATv2 | 50.1 | 66.6 | 40.2 | 45.7 |
| c4 | Transformer | 59.7 | 82.5 | 46.7 | 57.6 |
| c4 | PNA | 61.2 | 77.5 | 50.6 | 58.4 |
| c5 | GIN | 51.5 | 64.8 | 42.7 | 47.7 |
| c5 | GATv2 | 49.4 | 66.2 | 39.4 | 44.4 |
| c5 | Transformer | 59.3 | 76.7 | 48.3 | 55.3 |
| c5 | PNA | 59.6 | 72.7 | 50.5 | 57.4 |
| c6 | GIN | 45.7 | 59.0 | 37.3 | 39.9 |
| c6 | GATv2 | 36.7 | 36.2 | 37.4 | 31.9 |
| c6 | Transformer | 54.4 | 67.0 | 45.8 | 50.6 |
| c6 | PNA | 57.4 | 69.2 | 49.1 | 54.8 |
| c7 | GIN | 25.8 | 25.4 | 26.1 | 20.4 |
| c7 | GATv2 | 18.7 | 15.5 | 23.5 | 11.7 |
| c7 | Transformer | 19.3 | 15.9 | 24.7 | 13.2 |
| c7 | PNA | 37.3 | 42.8 | 33.1 | 30.6 |

## 3. Parameter-matched grid

`outputs/train/<model>/*_h-<hidden>/`. The grid again with a larger hidden size (GIN and GATv2 304, Transformer 236),
so that each operator has about PNA's parameter count (566,000 against PNA's 600,000 on c2). It tests whether PNA
leads because of its size. PNA itself is not re-run: its rows are in section 2.

| Config | Operator (hidden) | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN (304) | 36.7 | 40.3 | 33.8 | 34.2 |
| c1 | GATv2 (304) | 40.6 | 56.3 | 31.8 | 35.2 |
| c1 | Transformer (236) | 39.6 | 62.2 | 29.0 | 33.6 |
| c2 | GIN (304) | 51.7 | 65.4 | 42.8 | 46.6 |
| c2 | GATv2 (304) | 44.3 | 54.5 | 37.4 | 41.0 |
| c2 | Transformer (236) | 57.3 | 77.7 | 45.4 | 53.2 |
| c3 | GIN (304) | 48.4 | 61.1 | 40.1 | 44.7 |
| c3 | GATv2 (304) | 48.0 | 63.4 | 38.6 | 42.7 |
| c3 | Transformer (236) | 46.9 | 64.2 | 36.9 | 42.3 |
| c4 | GIN (304) | 53.8 | 70.4 | 43.6 | 50.9 |
| c4 | GATv2 (304) | 50.1 | 67.9 | 39.7 | 46.2 |
| c4 | Transformer (236) | 61.4 | 82.3 | 48.9 | 58.2 |
| c5 | GIN (304) | 52.5 | 67.5 | 43.0 | 48.5 |
| c5 | GATv2 (304) | 51.1 | 70.9 | 39.9 | 47.1 |
| c5 | Transformer (236) | 59.9 | 79.6 | 48.0 | 56.2 |
| c6 | GIN (304) | 45.8 | 49.5 | 42.5 | 42.8 |
| c6 | GATv2 (304) | 38.9 | 39.8 | 38.1 | 33.6 |
| c6 | Transformer (236) | 55.3 | 74.2 | 44.1 | 51.5 |
| c7 | GIN (304) | 25.8 | 25.7 | 26.0 | 20.0 |
| c7 | GATv2 (304) | 21.5 | 19.2 | 24.5 | 14.3 |
| c7 | Transformer (236) | 21.9 | 20.6 | 23.5 | 14.5 |

Mean test PR-AUC over c1..c7:

| | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| Hidden 128 (section 2) | 39.6 | 35.4 | 43.9 | 49.4 |
| Parameter-matched | 41.1 | 37.2 | 44.2 | – |

The larger size adds 0.3 to 1.8 points on average. PNA stays ahead in every configuration; the Transformer ties it
on c4 (58.2 against 58.4), as it nearly did at hidden 128. Size does not explain PNA's lead over GIN and GATv2.

## 4. Node encoding and tuned GFP

`outputs/train/<model>/*_enc-rwpe16/`, `*_gfp-tuned/`. Two changes to c4 and c5, one at a time: random-walk node
encoding (`rwpe16`), and GFP features built with tuned settings. "Default" repeats the row of section 2.

| Config | Operator | Variant | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|---|
| c4 | GIN | default | 53.0 | 75.5 | 40.8 | 49.2 |
| c4 | GIN | rwpe16 | 51.2 | 77.9 | 38.1 | 47.4 |
| c4 | GIN | tuned GFP | 48.1 | 73.6 | 35.7 | 42.0 |
| c4 | GATv2 | default | 50.1 | 66.6 | 40.2 | 45.7 |
| c4 | GATv2 | rwpe16 | 50.0 | 62.5 | 41.6 | 46.3 |
| c4 | GATv2 | tuned GFP | 51.2 | 67.0 | 41.4 | 47.5 |
| c4 | Transformer | default | 59.7 | 82.5 | 46.7 | 57.6 |
| c4 | Transformer | rwpe16 | 60.6 | 85.9 | 46.8 | 57.6 |
| c4 | Transformer | tuned GFP | 62.1 | 82.0 | 50.0 | 58.1 |
| c4 | PNA | default | 61.2 | 77.5 | 50.6 | 58.4 |
| c4 | PNA | rwpe16 | 61.3 | 82.4 | 48.8 | 57.1 |
| c4 | PNA | tuned GFP | 61.2 | 83.9 | 48.2 | 56.6 |
| c5 | GIN | default | 51.5 | 64.8 | 42.7 | 47.7 |
| c5 | GIN | rwpe16 | 53.5 | 72.6 | 42.3 | 48.6 |
| c5 | GIN | tuned GFP | 52.0 | 66.9 | 42.5 | 48.2 |
| c5 | GATv2 | default | 49.4 | 66.2 | 39.4 | 44.4 |
| c5 | GATv2 | rwpe16 | 50.8 | 67.8 | 40.7 | 46.4 |
| c5 | GATv2 | tuned GFP | 51.9 | 67.1 | 42.3 | 48.1 |
| c5 | Transformer | default | 59.3 | 76.7 | 48.3 | 55.3 |
| c5 | Transformer | rwpe16 | 59.4 | 75.7 | 48.9 | 55.9 |
| c5 | Transformer | tuned GFP | 61.1 | 84.1 | 48.0 | 57.3 |
| c5 | PNA | default | 59.6 | 72.7 | 50.5 | 57.4 |
| c5 | PNA | rwpe16 | 61.4 | 79.1 | 50.2 | 57.1 |
| c5 | PNA | tuned GFP | 61.8 | 81.1 | 49.9 | 57.0 |

- `rwpe16` changes PR-AUC by −1.9 to +2.0 points: no effect beyond the noise.
- Tuned GFP gives GATv2 +1.8 and +3.7, the Transformer +0.5 and +2.0, PNA −1.8 and −0.3, GIN −7.2 on c4 and +0.5
  on c5. No consistent gain.

## 5. Reverse message passing, port numbers, ego IDs

`outputs/reverse_ports_ego/train/<model>/`. The three adaptations of Egressy et al. (AAAI 2024) on c2, each alone
and added one after another. Every run here uses 4 sampling processes and mixed precision, so step 0 repeats the
fixed architecture with these settings. It is within 1.4 points of the c2 row of section 2.

Test PR-AUC:

| Step | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| 0 none | 43.2 | 38.5 | 55.3 | 57.7 |
| 1 port numbers | 41.7 | 42.7 | 56.9 | 56.6 |
| 2 ego IDs | 49.2 | 41.3 | 56.6 | 59.7 |
| 3 reverse MP | 45.0 | 40.2 | 54.7 | 57.7 |
| 4 reverse MP + port numbers | 47.8 | 45.2 | 59.1 | 60.3 |
| 5 all three | 49.0 | 50.0 | 60.4 | 58.7 |
| all three − none | +5.8 | +11.6 | +5.2 | +1.0 |

Test F1:

| Step | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| 0 none | 48.4 | 42.7 | 58.8 | 61.7 |
| 1 port numbers | 47.3 | 46.4 | 60.4 | 60.9 |
| 2 ego IDs | 52.6 | 46.1 | 60.0 | 62.6 |
| 3 reverse MP | 48.9 | 44.1 | 58.0 | 60.6 |
| 4 reverse MP + port numbers | 51.3 | 48.1 | 62.2 | 64.2 |
| 5 all three | 53.5 | 53.9 | 62.8 | 61.2 |

Test precision:

| Step | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| 0 none | 66.8 | 56.4 | 83.5 | 82.0 |
| 1 port numbers | 65.7 | 71.5 | 80.1 | 83.8 |
| 2 ego IDs | 64.7 | 60.7 | 80.7 | 85.3 |
| 3 reverse MP | 71.6 | 55.4 | 80.8 | 81.2 |
| 4 reverse MP + port numbers | 69.4 | 63.7 | 84.5 | 87.7 |
| 5 all three | 78.6 | 67.4 | 84.6 | 74.1 |

Test recall:

| Step | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| 0 none | 38.0 | 34.3 | 45.3 | 49.4 |
| 1 port numbers | 37.0 | 34.4 | 48.5 | 47.9 |
| 2 ego IDs | 44.3 | 37.2 | 47.7 | 49.4 |
| 3 reverse MP | 37.1 | 36.7 | 45.2 | 48.4 |
| 4 reverse MP + port numbers | 40.7 | 38.7 | 49.2 | 50.6 |
| 5 all three | 40.5 | 45.0 | 50.0 | 52.1 |

- All three together help GATv2 most, then GIN and the Transformer (last row of the PR-AUC table).
- Reverse message passing alone changes PR-AUC by less than 2 points for every operator.
- For GIN, ego IDs alone give as much as all three.
- PNA changes least. Its best step is reverse MP + port numbers, +2.6 against step 0.
- PNA step 4 is a second attempt. The first, with the same settings, stopped at epoch 5 with non-finite predictions
  (kept in `outputs/reverse_ports_ego/diverged/`, not a result). The cause is not established.
- Cost: reverse message passing makes an epoch 3.6 to 4.8 times longer (GIN 42 s to 153 s, PNA 137 s to 660 s on a
  Tesla T4). It also doubles the convolution weights, so a gain mixes direction with size.

## 6. GraphGPS test

`outputs/train/gps/`. A fifth operator outside the grid: each layer adds Performer attention over the sampled batch
to a local convolution (GIN or PNA). Parameters shared by all configs: 330,755 with GIN inside, 690,433 with PNA.

| Config | Local operator | Node encoding | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|---|
| c2 | GIN | none | 53.6 | 74.8 | 41.7 | 48.4 |
| c2 | GIN | rwpe16 | 51.7 | 62.4 | 44.2 | 46.5 |
| c2 | PNA | none | 57.8 | 68.9 | 49.7 | 54.5 |
| c2 | PNA | rwpe16 | 59.8 | 77.3 | 48.8 | 55.5 |
| c4 | GIN | none | 55.2 | 74.2 | 44.0 | 50.7 |
| c4 | GIN | rwpe16 | 55.5 | 69.7 | 46.1 | 52.3 |
| c4 | PNA | none | 60.7 | 81.6 | 48.4 | 57.0 |
| c4 | PNA | rwpe16 | 61.8 | 82.0 | 49.5 | 57.1 |

- With GIN inside it is above plain GIN (c2: 48.4 against 41.8; c4: 50.7 against 49.2) and below the Transformer
  and PNA.
- With PNA inside it does not beat plain PNA (c2: 54.5 against 58.0; c4: 57.0 against 58.4), with 1.6 times the
  parameters.

## 7. GATv2 without added self-loops

`outputs/side_tests/gat_self-loops-off/`. The grid's GATv2 runs with `self_loops: false`: PyG then keeps the real
self-loops of the graph and adds no synthetic ones.

| Config | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| c1 | 38.2 | 51.6 | 30.4 | 32.5 |
| c2 | 41.6 | 50.2 | 35.5 | 39.6 |
| c3 | 46.4 | 61.8 | 37.1 | 41.5 |
| c4 | 49.0 | 67.0 | 38.6 | 44.8 |
| c5 | 47.1 | 56.1 | 40.6 | 43.5 |
| c6 | 37.4 | 42.7 | 33.3 | 31.9 |
| c7 | 19.4 | 18.9 | 20.0 | 11.8 |

PR-AUC changes by −1.0 to +0.2 points against the GATv2 rows of section 2: no effect.

## 8. Elliptic++

`outputs/elliptic/train/`. The real dataset (README, "Elliptic++"): the wallet graph, time steps 1-25 / 26-33 / 34-42.
A row is scored per transaction: the probability of a transaction is the mean over its edges. These scores are not
comparable with sections 1 to 7 (different data, graph construction and label source), nor with the Elliptic papers
(another graph, other features, other test steps).

This table shows all three splits, not only test.

| Model | Split | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| LightGBM, baseline columns (14) | train | 86.6 | 94.9 | 79.6 | 95.0 |
| | validation | 64.0 | 76.3 | 55.1 | 68.6 |
| | test | 76.6 | 87.0 | 68.3 | 73.1 |
| LightGBM, baseline + GFP columns (55) | train | 90.7 | 98.7 | 83.9 | 97.7 |
| | validation | 68.5 | 94.5 | 53.7 | 75.8 |
| | test | 80.3 | 92.3 | 71.0 | 82.7 |

- `outputs/elliptic/train/lightgbm/`, run in `notebooks/lightgbm_elliptic_runs.ipynb`. One run each, seed 42, no
  graph and no search: the values are fixed (`conf/hyperparameters/lightgbm/fixed.yaml`: the HI-Small winner of
  section 1 with 100 trees). The round (75 in both runs) and the threshold were chosen on validation.
- With the GFP columns the test F1 is 3.7 points higher and the test PR-AUC 9.5 points higher.
- Validation is lower than test: its steps hold 21.2% illicit among the labelled transactions, against 9.7% in train
  and 9.3% in test.

**GNN grid.** `outputs/elliptic/train/<model>/`. The fixed architecture, seed 42, the same settings as section 2.
"Base" = the 14 baseline columns.

Test PR-AUC:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 76.1 | 73.6 | 63.0 | 75.9 |
| c2 | base | base | 83.8 | 69.5 | 79.7 | 86.7 |
| c3 | none | base + GFP | 84.7 | 83.3 | 83.7 | 83.0 |
| c4 | base + GFP | base + GFP | 85.6 | 83.4 | 81.5 | 81.4 |
| c5 | base | base + GFP | 86.0 | 83.4 | 85.4 | 87.2 |
| c6 | base | GFP | 85.5 | 81.0 | 81.1 | 87.0 |
| c7 | none | GFP | 83.1 | 81.1 | 82.3 | 80.2 |

- GFP in the classifier, no edge columns in message passing (c3 against c1): GIN +8.5, GATv2 +9.7, Transformer +20.7,
  PNA +7.0.
- Message passing over the baseline columns (c2 against c1): GIN +7.7, GATv2 −4.1, Transformer +16.7, PNA +10.8.
- GFP added to c2: in message passing and the classifier (c4): GIN +1.8, GATv2 +13.9, Transformer +1.8, PNA −5.3;
  in the classifier only (c5): GIN +2.2, GATv2 +13.9, Transformer +5.7, PNA +0.5.
- c5 is the best run of GIN, the Transformer and PNA. GATv2 c4 and c5 differ in the fourth digit only (83.37 and
  83.36); they are two separate runs.
- Transformer and PNA c4: at the threshold chosen on validation (0.41 and 0.50) the test precision is 48.6 and 50.6,
  so F1 is 61.5 and 63.1.
- One seed per run. How much two runs differ on this dataset has not been measured.

All four metrics:

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 69.3 | 70.4 | 68.2 | 76.1 |
| c1 | GATv2 | 74.0 | 86.5 | 64.7 | 73.6 |
| c1 | Transformer | 61.1 | 52.6 | 72.9 | 63.0 |
| c1 | PNA | 63.9 | 56.3 | 73.8 | 75.9 |
| c2 | GIN | 72.7 | 66.8 | 79.7 | 83.8 |
| c2 | GATv2 | 70.8 | 76.7 | 65.7 | 69.5 |
| c2 | Transformer | 70.1 | 67.5 | 73.0 | 79.7 |
| c2 | PNA | 83.0 | 87.8 | 78.8 | 86.7 |
| c3 | GIN | 79.6 | 81.0 | 78.3 | 84.7 |
| c3 | GATv2 | 77.2 | 76.2 | 78.1 | 83.3 |
| c3 | Transformer | 78.6 | 82.0 | 75.4 | 83.7 |
| c3 | PNA | 77.5 | 76.8 | 78.2 | 83.0 |
| c4 | GIN | 78.5 | 76.8 | 80.3 | 85.6 |
| c4 | GATv2 | 77.7 | 78.4 | 77.0 | 83.4 |
| c4 | Transformer | 61.5 | 48.6 | 83.6 | 81.5 |
| c4 | PNA | 63.1 | 50.6 | 83.8 | 81.4 |
| c5 | GIN | 82.2 | 85.3 | 79.4 | 86.0 |
| c5 | GATv2 | 77.7 | 77.6 | 77.8 | 83.4 |
| c5 | Transformer | 75.6 | 71.8 | 79.8 | 85.4 |
| c5 | PNA | 80.7 | 80.5 | 81.0 | 87.2 |
| c6 | GIN | 79.4 | 80.0 | 78.9 | 85.5 |
| c6 | GATv2 | 75.4 | 77.7 | 73.2 | 81.0 |
| c6 | Transformer | 69.9 | 63.4 | 78.0 | 81.1 |
| c6 | PNA | 81.8 | 83.2 | 80.5 | 87.0 |
| c7 | GIN | 79.5 | 79.6 | 79.5 | 83.1 |
| c7 | GATv2 | 76.0 | 79.4 | 72.8 | 81.1 |
| c7 | Transformer | 77.2 | 77.9 | 76.6 | 82.3 |
| c7 | PNA | 75.5 | 74.2 | 77.0 | 80.2 |

## 9. Transductive setting

`outputs/train/<model>/<run>_transductive/`. The grid of section 2 with message passing on the whole graph (all 5.1
million edges) for training, validation and test. Each split scores the same edges as in section 2; only the edges
the model can see change. Like section 5, these runs use 4 sampling processes and mixed precision; section 2 did not.

Test PR-AUC, change against section 2 in brackets:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 39.9 (+6.2) | 34.2 (+1.5) | 34.0 (−0.1) | 41.8 (+3.0) |
| c2 | base | base | 47.3 (+5.5) | 39.8 (+0.3) | 54.9 (+0.1) | 56.2 (−1.8) |
| c3 | none | base + GFP | 46.3 (+1.9) | 42.2 (+0.2) | 41.3 (0.0) | 45.4 (−2.4) |
| c4 | base + GFP | base + GFP | 50.8 (+1.6) | 46.4 (+0.7) | 55.7 (−1.9) | 56.6 (−1.8) |
| c5 | base | base + GFP | 52.3 (+4.6) | 46.2 (+1.8) | 56.2 (+0.9) | 56.4 (−1.0) |
| c6 | base | GFP | 44.5 (+4.6) | 33.4 (+1.5) | 52.2 (+1.5) | 53.6 (−1.2) |
| c7 | none | GFP | 24.5 (+4.1) | 13.3 (+1.6) | 14.2 (+0.9) | 27.8 (−2.8) |

- GIN gains in every configuration (+1.6 to +6.2). GATv2 gains a little in every configuration (+0.2 to +1.8). The
  Transformer stays within 2 points (−1.9 to +1.5). PNA loses in six configurations (−1.0 to −2.8) and gains on c1
  (+3.0).
- Only GIN gains clearly, and its gain is not about strength: GATv2, the weakest operator, gains +1.1 on average.
  GIN sums its neighbours, the other three average them (attention; PNA's mean, min, max, std). In section 2 GIN
  trains on a sparser graph than it is tested on (5.9 against 9.9 incoming edges per account on average). Its
  train − test PR-AUC gap, averaged over c1..c7, falls from 5.5 to 0.5 points here; for the other three it stays
  within 0.7 of its section 2 value.
- Seeing later transactions does not help. Here a validation transaction has the whole test period after it in the
  graph, yet validation PR-AUC changes as test does (mean over c1..c7, validation / test: GIN +1.9 / +4.1, GATv2
  +1.2 / +1.1, Transformer +0.4 / +0.2, PNA −1.2 / −1.1).
- Part of a change can come from the speed settings. Against the c2 runs with the same settings (section 5, step 0),
  the transductive c2 gives GIN +4.1, GATv2 +1.3, Transformer −0.4, PNA −1.5.
- PNA is still the best operator in every configuration but c3, where GIN is 0.9 higher. The best transductive run is
  PNA c4 (56.6); the best run overall is still PNA c4 of section 2 (58.4).

All four metrics:

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 44.6 | 58.1 | 36.2 | 39.9 |
| c1 | GATv2 | 39.6 | 56.2 | 30.6 | 34.2 |
| c1 | Transformer | 39.7 | 53.6 | 31.6 | 34.0 |
| c1 | PNA | 46.2 | 56.1 | 39.2 | 41.8 |
| c2 | GIN | 52.0 | 73.4 | 40.2 | 47.3 |
| c2 | GATv2 | 42.5 | 47.9 | 38.2 | 39.8 |
| c2 | Transformer | 58.0 | 78.0 | 46.2 | 54.9 |
| c2 | PNA | 60.5 | 82.5 | 47.8 | 56.2 |
| c3 | GIN | 49.3 | 65.3 | 39.6 | 46.3 |
| c3 | GATv2 | 46.6 | 57.8 | 39.0 | 42.2 |
| c3 | Transformer | 45.8 | 57.2 | 38.1 | 41.3 |
| c3 | PNA | 48.2 | 63.5 | 38.8 | 45.4 |
| c4 | GIN | 54.4 | 83.2 | 40.4 | 50.8 |
| c4 | GATv2 | 51.0 | 71.3 | 39.6 | 46.4 |
| c4 | Transformer | 59.9 | 81.7 | 47.3 | 55.7 |
| c4 | PNA | 59.6 | 78.8 | 47.9 | 56.6 |
| c5 | GIN | 55.6 | 70.6 | 45.8 | 52.3 |
| c5 | GATv2 | 50.9 | 65.6 | 41.6 | 46.2 |
| c5 | Transformer | 59.0 | 73.4 | 49.3 | 56.2 |
| c5 | PNA | 58.4 | 74.8 | 47.9 | 56.4 |
| c6 | GIN | 48.9 | 59.8 | 41.3 | 44.5 |
| c6 | GATv2 | 38.6 | 37.9 | 39.4 | 33.4 |
| c6 | Transformer | 54.4 | 64.2 | 47.2 | 52.2 |
| c6 | PNA | 56.3 | 70.8 | 46.8 | 53.6 |
| c7 | GIN | 27.3 | 24.4 | 31.0 | 24.5 |
| c7 | GATv2 | 20.8 | 18.4 | 24.0 | 13.3 |
| c7 | Transformer | 20.8 | 19.6 | 22.1 | 14.2 |
| c7 | PNA | 33.0 | 35.0 | 31.2 | 27.8 |

## Not in this file

- The GNN search (8 studies) and the final retrain of its winners: not run yet.
- Earlier LightGBM and MLP searches made with other methods (`outputs/superseded/`): replaced by section 1.
- Timing, memory and pilot runs (`outputs/side_tests/`): they measure speed, not model quality.
