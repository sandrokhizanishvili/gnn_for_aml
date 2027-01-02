# Results

Test scores of every finished experiment in this repository; their train and validation scores are in section 14.
Data: IBM AML HI-Small, split in time 60 / 20 / 20 (sections 1 to 7 and 9 to 11), at random (sections 12 and 13) or
by community (section 15); Elliptic++ in section 8. Section 17 has LightGBM on all four splits.
Section 18 repeats the GNN grids of HI-Small with five seeds, section 19 has those of Elliptic++ with five seeds.
Section 20 explains 13 laundering attempts and shows which laundering no model finds.

How to read the tables:
- Every score is in percent (61.3 means 0.613), on the test split unless the table says otherwise.
- F1, precision and recall use the threshold chosen on validation. PR-AUC needs no threshold.
- Every GNN run outside sections 18 and 19 is one run with seed 42. Two runs of the same model can differ by about 2 points, so smaller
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
- One seed per run. Section 19 has the same grid with five seeds.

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

## 10. Later days in the test graph

`outputs/rescore/<model>/<run>/seed-42/`, `outputs/explain/`. The trained models of section 2, not trained again,
score the same test transactions with the 8 days after the cutoff (11-18 Sep: 1,108 transactions, 655 laundering)
added to the test graph as neighbours. Each run scores the test set twice with the same settings, without and with
the later days; "without" equals section 2 within 0.2 points. LightGBM is not scored again: its columns look back in
time, so the later days cannot change its scores.

Test PR-AUC with the later days, change against without in brackets:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 34.5 (+0.9) | 33.3 (+0.5) | 34.7 (+0.7) | 40.7 (+2.1) |
| c2 | base | base | 46.9 (+5.1) | 40.2 (+0.7) | 56.7 (+1.9) | 59.1 (+1.1) |
| c3 | none | base + GFP | 43.9 (−0.4) | 42.1 (+0.1) | 41.6 (+0.2) | 48.5 (+0.8) |
| c4 | base + GFP | base + GFP | 51.5 (+2.3) | 46.1 (+0.4) | 58.6 (+1.0) | 59.4 (+1.1) |
| c5 | base | base + GFP | 50.0 (+2.3) | 44.6 (+0.2) | 56.8 (+1.5) | 58.7 (+1.4) |
| c6 | base | GFP | 42.6 (+2.7) | 33.2 (+1.3) | 51.4 (+0.7) | 55.7 (+0.9) |
| c7 | none | GFP | 20.9 (+0.6) | 12.1 (+0.4) | 13.6 (+0.4) | 33.5 (+3.0) |

- The later days raise test PR-AUC in 27 of 28 runs; mean change GIN +1.9, GATv2 +0.5, Transformer +0.9, PNA +1.5.
  It falls in GIN c3 (−0.4).
- The largest change is GIN c2 (+5.1). PNA c4 stays the best run: 59.4.
- The change sits in the test transactions with an account that is active in the later days: 399 laundering and
  5,062 licit transactions (PNA c2). 625 of their scores move by more than 0.01, against 106 of the other 1,009,987
  (two steps from such an account, or another neighbour sample). Their laundering PR-AUC (against all licit) goes
  from 81.1 to 85.2; the other 744 laundering transactions stay at 36.8 / 36.4.
- Their licit transactions rise too: mean score 1.03% without, 2.11% with. In the later days almost every account is
  a laundering account, so this run cannot tell apart "the model sees the rest of the attempt" from "the account is
  still active after the cutoff".
- The 245 explained transactions (the test transactions of the 73 attempts of two or more transactions that start
  in the test window), PNA c2, PR-AUC against all licit test transactions:

| Laundering transactions | Transactions | PR-AUC without | PR-AUC with | Caught without | Caught with |
|---|---|---|---|---|---|
| attempt ends after the cutoff | 220 | 77.4 | 82.8 | 82.3 | 88.2 |
| attempt ends in the test window | 25 | 16.2 | 15.8 | 48.0 | 48.0 |
| both (the 245 explained) | 245 | 75.3 | 80.0 | 78.8 | 84.1 |
| other test laundering | 898 | 47.5 | 47.9 | 41.3 | 41.8 |
| whole test set | 1,143 | 58.0 | 59.1 | 49.3 | 50.8 |

"Caught" = share with a score at or above the run's threshold.

**Explanations** (test transactions only)

LightGBM final, seed 42, exact Shapley values (log-odds), mean absolute value over the 245 explained laundering
transactions and 1,000 random licit test transactions:

| Column | Laundering | Licit |
|---|---|---|
| PayFmt_ACH | 4.65 | 0.60 |
| Dt_Src_Log | 1.35 | 0.28 |
| Amount_Log | 1.20 | 0.20 |
| source_ratio_out (GFP) | 0.84 | 0.29 |
| Dt_Dst_Log | 0.60 | 0.10 |
| dest_ratio_in (GFP) | 0.49 | 0.21 |
| Is_Self_Loop | 0.42 | 0.23 |
| source_avg_ts_in (GFP) | 0.27 | 0.02 |

- Every explained laundering transaction is an ACH payment; the ACH column carries the largest values.
- 3 of the 8 largest are GFP columns.

PNA c2, GNNExplainer on the neighbourhood sampled for each explained transaction (with the later days):

| Per explained transaction (mean) | Value |
|---|---|
| Neighbour edges | 178 |
| of them in its own attempt | 3.9 |
| of them in the later days | 7.4 |
| Share of the total weight on its own attempt | 2.9% |
| Share of the total weight on the later days | 6.1% |

- Mean weight of one edge: own attempt 0.42, other laundering 0.37, licit 0.30.
- Per typology: `notebooks/old/later_days_results.ipynb` (not versioned), A4; pictures of the first and last transaction of 17
  attempts: A5.

All four metrics, with the later days:

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 37.6 | 42.3 | 33.8 | 34.5 |
| c1 | GATv2 | 38.9 | 51.4 | 31.3 | 33.3 |
| c1 | Transformer | 36.0 | 35.8 | 36.2 | 34.7 |
| c1 | PNA | 46.1 | 58.5 | 38.1 | 40.7 |
| c2 | GIN | 52.7 | 74.4 | 40.8 | 46.9 |
| c2 | GATv2 | 43.0 | 52.1 | 36.7 | 40.2 |
| c2 | Transformer | 60.7 | 81.8 | 48.3 | 56.7 |
| c2 | PNA | 62.2 | 80.1 | 50.8 | 59.1 |
| c3 | GIN | 48.1 | 67.4 | 37.4 | 43.9 |
| c3 | GATv2 | 46.8 | 59.5 | 38.6 | 42.1 |
| c3 | Transformer | 45.1 | 52.8 | 39.4 | 41.6 |
| c3 | PNA | 52.6 | 71.1 | 41.7 | 48.5 |
| c4 | GIN | 55.3 | 76.1 | 43.4 | 51.5 |
| c4 | GATv2 | 50.4 | 66.8 | 40.4 | 46.1 |
| c4 | Transformer | 61.2 | 83.1 | 48.5 | 58.6 |
| c4 | PNA | 62.2 | 76.8 | 52.2 | 59.4 |
| c5 | GIN | 53.8 | 65.5 | 45.7 | 50.0 |
| c5 | GATv2 | 49.5 | 66.2 | 39.5 | 44.6 |
| c5 | Transformer | 60.6 | 75.8 | 50.5 | 56.8 |
| c5 | PNA | 60.5 | 72.2 | 52.1 | 58.7 |
| c6 | GIN | 47.9 | 58.6 | 40.5 | 42.6 |
| c6 | GATv2 | 37.5 | 36.0 | 39.2 | 33.2 |
| c6 | Transformer | 55.1 | 65.1 | 47.8 | 51.4 |
| c6 | PNA | 58.5 | 68.3 | 51.1 | 55.7 |
| c7 | GIN | 25.8 | 25.4 | 26.2 | 20.9 |
| c7 | GATv2 | 18.7 | 15.5 | 23.4 | 12.1 |
| c7 | Transformer | 19.8 | 16.2 | 25.4 | 13.6 |
| c7 | PNA | 38.6 | 42.8 | 35.2 | 33.5 |

## 11. Transductive with the later days

`outputs/train/<model>/<run>_transductive_later-days/`. The grid of section 9 with the 8 days after the cutoff
(11-18 Sep: 1,108 transactions, 655 laundering) added to the whole graph as neighbours, never scored. Every split
scores the same edges with the same labels as in section 9; only the edges message passing sees change. Same speed
settings as section 9.

Test PR-AUC, change against section 9 in brackets:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 40.0 (+0.1) | 34.2 (0.0) | 35.0 (+1.0) | 42.1 (+0.3) |
| c2 | base | base | 50.9 (+3.5) | 41.1 (+1.3) | 56.6 (+1.7) | 57.8 (+1.7) |
| c3 | none | base + GFP | 44.8 (−1.5) | 42.2 (0.0) | 41.5 (+0.2) | 43.2 (−2.2) |
| c4 | base + GFP | base + GFP | 53.7 (+2.9) | 47.0 (+0.6) | 56.8 (+1.1) | 58.0 (+1.4) |
| c5 | base | base + GFP | 54.5 (+2.2) | 46.3 (+0.1) | 57.8 (+1.6) | 59.1 (+2.8) |
| c6 | base | GFP | 46.8 (+2.3) | 32.5 (−0.8) | 52.8 (+0.7) | 55.6 (+2.0) |
| c7 | none | GFP | 23.6 (−0.9) | 13.1 (−0.2) | 14.8 (+0.7) | 28.7 (+0.9) |

- Test PR-AUC rises in 22 of 28 runs; mean change GIN +1.2, GATv2 +0.1, Transformer +1.0, PNA +1.0. Validation
  PR-AUC changes by at most 0.3 on average (GIN −0.1, GATv2 +0.1, Transformer +0.2, PNA +0.3).
- The gain needs edge columns in message passing. On c2, c4, c5 and c6 the mean change is GIN +2.7, GATv2 +0.3,
  Transformer +1.3, PNA +2.0. On c1, c3 and c7 (no edge columns in message passing) the changes (−2.2 to +1.0) are
  within the seed noise.
- The change sits in the test transactions with an account that is active in the later days: 399 laundering and
  5,062 licit (from `predictions.csv`). On c2 their laundering PR-AUC (against all licit) goes from 65.0 to 75.9
  (GIN), 56.6 to 59.9 (GATv2), 77.4 to 81.9 (Transformer), 78.7 to 83.1 (PNA). The other 744 laundering
  transactions stay within 0.8.
- Their licit transactions rise too (c2 mean score: GIN 0.99% to 1.55%, PNA 0.82% to 1.49%). As in section 10, these
  runs cannot tell apart "the model sees the rest of the attempt" from "the account is still active after the cutoff".
- The best run is PNA c5 (59.1), 0.7 above the best run of section 2 (PNA c4, 58.4): within the seed noise.

All four metrics:

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 45.3 | 64.2 | 35.0 | 40.0 |
| c1 | GATv2 | 39.8 | 55.3 | 31.1 | 34.2 |
| c1 | Transformer | 36.6 | 36.2 | 37.1 | 35.0 |
| c1 | PNA | 43.9 | 48.8 | 39.9 | 42.1 |
| c2 | GIN | 55.8 | 79.1 | 43.0 | 50.9 |
| c2 | GATv2 | 44.6 | 52.8 | 38.6 | 41.1 |
| c2 | Transformer | 60.1 | 77.7 | 49.0 | 56.6 |
| c2 | PNA | 61.2 | 88.0 | 46.9 | 57.8 |
| c3 | GIN | 47.7 | 57.6 | 40.8 | 44.8 |
| c3 | GATv2 | 47.0 | 59.8 | 38.7 | 42.2 |
| c3 | Transformer | 45.7 | 56.4 | 38.4 | 41.5 |
| c3 | PNA | 47.0 | 68.1 | 35.9 | 43.2 |
| c4 | GIN | 56.5 | 74.2 | 45.6 | 53.7 |
| c4 | GATv2 | 50.8 | 69.7 | 40.0 | 47.0 |
| c4 | Transformer | 59.9 | 75.2 | 49.7 | 56.8 |
| c4 | PNA | 62.0 | 79.9 | 50.6 | 58.0 |
| c5 | GIN | 57.8 | 78.1 | 45.8 | 54.5 |
| c5 | GATv2 | 50.3 | 66.1 | 40.6 | 46.3 |
| c5 | Transformer | 62.0 | 82.2 | 49.8 | 57.8 |
| c5 | PNA | 62.3 | 83.2 | 49.8 | 59.1 |
| c6 | GIN | 50.5 | 60.8 | 43.2 | 46.8 |
| c6 | GATv2 | 38.0 | 36.9 | 39.2 | 32.5 |
| c6 | Transformer | 56.8 | 76.5 | 45.2 | 52.8 |
| c6 | PNA | 59.4 | 77.9 | 48.0 | 55.6 |
| c7 | GIN | 29.2 | 31.9 | 26.9 | 23.6 |
| c7 | GATv2 | 21.6 | 21.7 | 21.5 | 13.1 |
| c7 | Transformer | 22.1 | 21.0 | 23.4 | 14.8 |
| c7 | PNA | 31.5 | 30.7 | 32.3 | 28.7 |

## 12. Transductive with a random split of the transactions

`outputs/train/<model>/<run>_transductive_later-days_split-random-transactions/`. The grid of section 11 with a
stratified random split: the 5,077,237 transactions before the cutoff are divided 60 / 20 / 20 at random (one fixed
split, the same for every run), laundering and licit apart, so every split holds 0.089% laundering (2,713 / 904 /
905). The graph, its features and the later days are those of section 11. The transactions of one laundering attempt
fall into different splits, so these scores are optimistic on purpose. The test transactions are not those of
section 11, so the changes below compare two different test sets.

Test PR-AUC, change against section 11 in brackets:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 41.4 (+1.4) | 35.5 (+1.3) | 35.0 (0.0) | 43.1 (+0.9) |
| c2 | base | base | 54.3 (+3.5) | 44.1 (+3.0) | 56.2 (−0.3) | 58.3 (+0.4) |
| c3 | none | base + GFP | 48.0 (+3.2) | 43.2 (+1.0) | 42.5 (+1.0) | 48.4 (+5.3) |
| c4 | base + GFP | base + GFP | 56.4 (+2.7) | 49.9 (+2.9) | 57.3 (+0.5) | 60.1 (+2.1) |
| c5 | base | base + GFP | 55.7 (+1.1) | 48.7 (+2.4) | 57.1 (−0.7) | 59.3 (+0.2) |
| c6 | base | GFP | 48.2 (+1.3) | 33.7 (+1.2) | 51.4 (−1.4) | 55.8 (+0.1) |
| c7 | none | GFP | 24.9 (+1.3) | 17.0 (+3.9) | 18.5 (+3.7) | 30.3 (+1.6) |

- The random split raises the scores only a little. Test PR-AUC rises in 25 of 28 runs; mean change GIN +2.1,
  GATv2 +2.2, Transformer +0.4, PNA +1.5. Most changes are within the seed noise of about 2 points.
- The gain does not need message passing. Mean change on c1, c3 and c7 (no edge columns in message passing): GIN +2.0,
  GATv2 +2.1, Transformer +1.6, PNA +2.6. On c2, c4, c5 and c6: GIN +2.2, GATv2 +2.4, Transformer −0.5, PNA +0.7.
- Train, validation and test now score alike (PNA c2 PR-AUC: 60.0 / 58.3 / 58.3; section 11: 54.3 / 59.8 / 57.8).
- The best run is PNA c4 (60.1), 1.0 above the best run of section 11 (PNA c5, 59.1): within the seed noise.

**What the GNN uses** (`outputs/explain/<model>/<run>_transductive_later-days_split-random-transactions/`, GNNExplainer
on GIN c2 and PNA c2). Explained: the 518 test laundering transactions of the 218 attempts with two or more
transactions.

| Per explained transaction (mean) | GIN c2 | PNA c2 |
|---|---|---|
| Model score | 85.0% | 88.7% |
| Neighbour edges | 178 | 178 |
| of them in its own attempt | 5.1 | 5.1 |
| of them in its own attempt and in training | 2.7 | 2.7 |
| Share of the total weight on its own attempt | 3.4% | 3.3% |
| of it on the training transactions of the attempt | 1.8% | 1.8% |
| Share of the total weight on the later days | 1.3% | 1.3% |

- Mean weight of one edge, PNA: own attempt 0.40, other laundering 0.38, licit 0.30. GIN: 0.40, 0.41, 0.31. Section 10
  gave nearly the same (0.42, 0.37, 0.30): with the random split the GNN does not lean more on the edges of the
  attempt.

Test laundering transactions by how many transactions of their attempt are in training (c2):

| Attempt transactions in training | Transactions | Mean score GIN | Mean score PNA | Caught GIN | Caught PNA |
|---|---|---|---|---|---|
| 0 | 27 | 96.2 | 97.2 | 96.3 | 100.0 |
| 1-2 | 62 | 86.5 | 90.1 | 77.4 | 90.3 |
| 3-5 | 115 | 83.6 | 88.3 | 80.0 | 87.8 |
| 6 or more | 314 | 84.2 | 87.8 | 79.9 | 86.6 |
| not in an attempt | 387 | 15.1 | 17.6 | 1.0 | 1.8 |

- The score does not rise with the number of the attempt's transactions in training: no sign that the model
  recognises an attempt from its training transactions.
- The 387 laundering transactions outside every attempt of the patterns file are almost never caught, so recall
  cannot go much above 57% (518 of 905).
- Per typology and pictures of the first and last transaction of eight attempts:
  `notebooks/old/random_split_results.ipynb` (not versioned), parts 2 to 5 (saved for PNA; `MODEL = 'gin'` gives GIN).

All four metrics:

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 49.4 | 69.5 | 38.3 | 41.4 |
| c1 | GATv2 | 41.3 | 63.0 | 30.7 | 35.5 |
| c1 | Transformer | 40.6 | 58.3 | 31.2 | 35.0 |
| c1 | PNA | 48.8 | 73.2 | 36.6 | 43.1 |
| c2 | GIN | 60.4 | 86.3 | 46.5 | 54.3 |
| c2 | GATv2 | 48.4 | 71.6 | 36.6 | 44.1 |
| c2 | Transformer | 61.3 | 82.4 | 48.7 | 56.2 |
| c2 | PNA | 63.0 | 82.1 | 51.2 | 58.3 |
| c3 | GIN | 53.0 | 75.2 | 40.9 | 48.0 |
| c3 | GATv2 | 48.6 | 63.2 | 39.4 | 43.2 |
| c3 | Transformer | 48.3 | 66.6 | 37.9 | 42.5 |
| c3 | PNA | 53.7 | 82.4 | 39.8 | 48.4 |
| c4 | GIN | 62.4 | 85.9 | 49.1 | 56.4 |
| c4 | GATv2 | 55.7 | 76.2 | 43.9 | 49.9 |
| c4 | Transformer | 61.8 | 90.1 | 47.1 | 57.3 |
| c4 | PNA | 64.3 | 87.6 | 50.8 | 60.1 |
| c5 | GIN | 61.6 | 85.0 | 48.3 | 55.7 |
| c5 | GATv2 | 53.5 | 70.2 | 43.2 | 48.7 |
| c5 | Transformer | 60.6 | 85.2 | 47.1 | 57.1 |
| c5 | PNA | 63.2 | 85.8 | 50.1 | 59.3 |
| c6 | GIN | 54.3 | 71.1 | 44.0 | 48.2 |
| c6 | GATv2 | 40.6 | 50.7 | 33.8 | 33.7 |
| c6 | Transformer | 56.4 | 78.5 | 44.0 | 51.4 |
| c6 | PNA | 60.5 | 82.3 | 47.8 | 55.8 |
| c7 | GIN | 30.9 | 40.1 | 25.1 | 24.9 |
| c7 | GATv2 | 25.4 | 34.1 | 20.2 | 17.0 |
| c7 | Transformer | 26.3 | 33.3 | 21.7 | 18.5 |
| c7 | PNA | 36.2 | 53.4 | 27.4 | 30.3 |

## 13. Transductive with a random split of the laundering attempts

`outputs/train/<model>/<run>_transductive_later-days_split-random-attempts/`. The split of section 12 with every
laundering attempt of the patterns file moved whole into one split: the 363 attempts before the cutoff are divided
60 / 20 / 20 within each typology (212 / 73 / 78 attempts). Every other transaction keeps its split of section 12.
Laundering per split: 2,575 / 999 / 948 (0.085% / 0.098% / 0.093%). No attempt now has labelled transactions in both
training and test. Message passing still runs over all edges, so a test transaction still sees the rest of its
attempt as neighbours, only without labels. The test set differs from section 12 only in the attempt transactions.

Test PR-AUC, change against section 12 in brackets:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 41.0 (−0.4) | 34.8 (−0.8) | 34.5 (−0.6) | 46.5 (+3.4) |
| c2 | base | base | 55.5 (+1.1) | 43.3 (−0.8) | 57.9 (+1.6) | 60.4 (+2.2) |
| c3 | none | base + GFP | 48.6 (+0.6) | 44.6 (+1.4) | 43.2 (+0.7) | 48.9 (+0.5) |
| c4 | base + GFP | base + GFP | 56.2 (−0.2) | 49.9 (0.0) | 60.1 (+2.8) | 60.8 (+0.7) |
| c5 | base | base + GFP | 56.5 (+0.8) | 48.9 (+0.2) | 59.1 (+1.9) | 60.8 (+1.5) |
| c6 | base | GFP | 51.9 (+3.8) | 39.4 (+5.7) | 54.1 (+2.7) | 59.5 (+3.7) |
| c7 | none | GFP | 27.0 (+2.0) | 20.2 (+3.2) | 20.7 (+2.2) | 32.9 (+2.7) |

- Keeping attempts whole does not lower the scores. Test PR-AUC is higher than in section 12 in 23 of 28 runs; mean
  change GIN +1.1, GATv2 +1.3, Transformer +1.6, PNA +2.1, mostly within the seed noise. Against section 11 (split
  in time) it is higher in 27 of 28 runs.
- Part of the rise comes from the test set: 565 of its 948 laundering transactions (59.6%) belong to an attempt,
  against 522 of 905 (57.7%) in section 12, and the model catches almost only those (table below).
- Train, validation and test score alike (PNA c2 PR-AUC: 58.8 / 62.1 / 60.4).
- The best run is PNA c5 (60.8; PNA c4 rounds to the same), 0.7 above the best run of section 12 (PNA c4, 60.1):
  within the seed noise.

Test laundering transactions in an attempt of any size or in none (c2; caught = above the validation threshold):

| | Transactions, section 12 / 13 | Caught GIN, 12 / 13 | Caught PNA, 12 / 13 |
|---|---|---|---|
| In an attempt | 522 / 565 | 80.7 / 78.6 | 88.1 / 86.0 |
| In no attempt | 383 / 383 | 0.0 / 0.3 | 0.8 / 1.6 |

- Attempt transactions are caught as often as in section 12. Over the 28 runs the share caught changes by +0.1 on
  average (−5.6 to +7.5). So the scores of section 12 did not come from labelled transactions of the same attempt
  in training. The model may still use the unlabelled rest of the attempt in message passing; this split cannot rule
  that out.
- Laundering outside every attempt is almost never caught (at most 1.6% in any run), so recall cannot go much above
  60%.
- By typology (c2, PNA), the share of attempt transactions caught goes from 68% (STACK) and 71% (BIPARTITE) to 98%
  (FAN-OUT).
- The same table in counts (c2, section 12 / 13): in an attempt GIN 421 / 444, PNA 460 / 486 caught; in no attempt
  GIN 0 / 1, PNA 3 / 6. Over all 28 runs, at most 4 of the 383 in no attempt are caught in any run of section 12 and
  at most 6 in section 13.

Laundering transactions in an attempt, per split (`edge_id` in `attempts` of `data/later_days.pt`):

| Split | Training | Validation | Test |
|---|---|---|---|
| Section 12 | 1,516 of 2,713 (55.9%) | 516 of 904 (57.1%) | 522 of 905 (57.7%) |
| Section 13 | 1,378 of 2,575 (53.5%) | 611 of 999 (61.2%) | 565 of 948 (59.6%) |

PR-AUC on the attempt transactions: every licit transaction of the split and its laundering transactions in an
attempt, the laundering in no attempt left out; from `predictions.csv` (column `prob`) of each run.

| Config | Operator | Section 12, train / test | Section 13, train / test |
|---|---|---|---|
| c1 | GIN | 65.3 / 65.5 | 62.1 / 62.7 |
| c1 | GATv2 | 53.4 / 57.2 | 51.8 / 54.1 |
| c1 | Transformer | 52.6 / 56.5 | 51.7 / 53.6 |
| c1 | PNA | 67.4 / 67.6 | 67.3 / 70.7 |
| c2 | GIN | 85.1 / 83.3 | 84.9 / 82.5 |
| c2 | GATv2 | 66.8 / 70.2 | 64.3 / 66.9 |
| c2 | Transformer | 88.4 / 85.4 | 87.6 / 85.4 |
| c2 | PNA | 90.4 / 88.8 | 90.3 / 88.3 |
| c3 | GIN | 76.4 / 75.9 | 74.9 / 74.5 |
| c3 | GATv2 | 70.6 / 69.3 | 68.3 / 69.5 |
| c3 | Transformer | 69.1 / 68.2 | 66.4 / 67.3 |
| c3 | PNA | 76.1 / 75.8 | 73.0 / 74.6 |
| c4 | GIN | 90.8 / 85.4 | 90.7 / 82.3 |
| c4 | GATv2 | 82.4 / 79.2 | 81.3 / 77.2 |
| c4 | Transformer | 93.8 / 86.8 | 93.9 / 88.1 |
| c4 | PNA | 95.2 / 91.3 | 93.4 / 88.8 |
| c5 | GIN | 88.3 / 85.5 | 86.5 / 83.8 |
| c5 | GATv2 | 79.2 / 77.3 | 75.5 / 75.7 |
| c5 | Transformer | 90.3 / 86.9 | 89.2 / 87.0 |
| c5 | PNA | 93.2 / 89.4 | 92.5 / 89.6 |
| c6 | GIN | 79.4 / 73.7 | 77.7 / 77.8 |
| c6 | GATv2 | 57.4 / 53.8 | 55.1 / 60.9 |
| c6 | Transformer | 83.7 / 78.4 | 82.6 / 80.2 |
| c6 | PNA | 89.2 / 83.9 | 88.0 / 87.7 |
| c7 | GIN | 42.7 / 38.3 | 39.8 / 40.5 |
| c7 | GATv2 | 29.4 / 27.2 | 23.4 / 31.4 |
| c7 | Transformer | 32.9 / 29.6 | 24.7 / 32.0 |
| c7 | PNA | 52.8 / 46.5 | 46.9 / 49.0 |

- Keeping attempts whole does not lower the test score on the attempt transactions: from section 12 to 13 it changes
  by +0.2 on average (from the rounded values: −3.3 to +7.1; higher in 13 runs, equal in 1, lower in 14). No sign
  that the models of section 12 relied on labelled transactions of the same attempt in training.
- Training PR-AUC is below test in 25 of 28 runs of section 13 because training holds fewer attempt transactions
  (53.5% of its laundering against 59.6%). On the attempt transactions alone, train minus test is +0.1 on average
  in section 13 (higher in 13 of 28) and +2.3 in section 12 (higher in 23 of 28).

All four metrics:

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 46.6 | 62.8 | 37.0 | 41.0 |
| c1 | GATv2 | 40.8 | 61.3 | 30.6 | 34.8 |
| c1 | Transformer | 39.6 | 59.1 | 29.7 | 34.5 |
| c1 | PNA | 53.8 | 78.4 | 40.9 | 46.5 |
| c2 | GIN | 60.5 | 85.2 | 46.9 | 55.5 |
| c2 | GATv2 | 47.4 | 60.5 | 38.9 | 43.3 |
| c2 | Transformer | 62.4 | 81.0 | 50.7 | 57.9 |
| c2 | PNA | 65.1 | 87.4 | 51.9 | 60.4 |
| c3 | GIN | 52.0 | 78.3 | 38.9 | 48.6 |
| c3 | GATv2 | 48.3 | 65.1 | 38.4 | 44.6 |
| c3 | Transformer | 47.6 | 59.0 | 39.9 | 43.2 |
| c3 | PNA | 53.3 | 72.5 | 42.2 | 48.9 |
| c4 | GIN | 62.1 | 88.3 | 47.9 | 56.2 |
| c4 | GATv2 | 54.8 | 72.2 | 44.2 | 49.9 |
| c4 | Transformer | 64.1 | 89.0 | 50.1 | 60.1 |
| c4 | PNA | 64.5 | 89.2 | 50.5 | 60.8 |
| c5 | GIN | 61.3 | 84.0 | 48.2 | 56.5 |
| c5 | GATv2 | 52.6 | 66.8 | 43.4 | 48.9 |
| c5 | Transformer | 63.3 | 84.9 | 50.4 | 59.1 |
| c5 | PNA | 64.9 | 85.4 | 52.3 | 60.8 |
| c6 | GIN | 56.6 | 78.8 | 44.2 | 51.9 |
| c6 | GATv2 | 45.3 | 55.8 | 38.1 | 39.4 |
| c6 | Transformer | 58.3 | 78.3 | 46.4 | 54.1 |
| c6 | PNA | 62.3 | 78.0 | 51.9 | 59.5 |
| c7 | GIN | 32.1 | 39.2 | 27.2 | 27.0 |
| c7 | GATv2 | 28.6 | 32.7 | 25.4 | 20.2 |
| c7 | Transformer | 29.4 | 35.6 | 25.0 | 20.7 |
| c7 | PNA | 36.8 | 44.8 | 31.2 | 32.9 |

## 14. Train and validation scores

The runs of the test tables above, read from the same `results.json` files. In the grids each cell is
train / validation.

- The best epoch and the threshold were chosen on validation, so validation scores are slightly optimistic. Test
  is the score to compare.
- On HI-Small, validation and test hold more laundering (0.107% and 0.113% of transactions) than train (0.075%), so
  precision and PR-AUC can be higher on validation than on train. In section 12 every split holds 0.089%; in
  section 13, 0.085% / 0.098% / 0.093%; in section 15, 0.091% / 0.101% / 0.071%.
- Section 10 has no rows: it trains nothing and uses the models of section 2.

### Section 1: baselines without a graph

The final retrain fits train + validation, so here both splits are training data. Mean ± standard deviation over
the five seeds.

| Model | Split | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| LightGBM | train | 61.1 ± 0.4 | 84.8 ± 1.0 | 47.8 ± 0.3 | 61.7 ± 0.3 |
| | validation | 70.0 ± 0.6 | 85.5 ± 0.9 | 59.2 ± 0.5 | 70.5 ± 0.1 |
| MLP | train | 52.7 ± 0.5 | 70.5 ± 3.8 | 42.1 ± 0.7 | 48.6 ± 0.2 |
| | validation | 62.2 ± 1.0 | 73.5 ± 3.7 | 54.0 ± 0.7 | 60.3 ± 0.5 |

Held-out validation, from the search winner trained on train only (`outputs/tuning/<model>/recipe.json`): LightGBM
PR-AUC 55.5, F1 59.7; MLP PR-AUC 48.1, F1 54.6. The search kept no other validation metric.

LightGBM on fewer columns (seed 42, the same retrain on train + validation):

| Columns | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| Baseline (20) | 50.5 / 58.8 | 69.2 / 72.9 | 39.7 / 49.3 | 48.0 / 58.7 |
| GFP (61) | 42.1 / 51.5 | 68.9 / 69.8 | 30.3 / 40.9 | 39.0 / 46.7 |
| Baseline + GFP (81) | 60.8 / 70.4 | 84.6 / 86.2 | 47.5 / 59.4 | 61.6 / 70.4 |

### Section 2: fixed-architecture grid

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 42.2 / 43.5 | 48.2 / 64.0 | 37.6 / 33.0 | 38.4 / 37.6 |
| c1 | GATv2 | 33.9 / 43.1 | 35.8 / 59.7 | 32.1 / 33.7 | 29.9 / 35.3 |
| c1 | Transformer | 29.2 / 42.4 | 24.6 / 52.0 | 36.0 / 35.8 | 30.0 / 34.7 |
| c1 | PNA | 46.8 / 48.7 | 59.3 / 77.3 | 38.6 / 35.6 | 40.8 / 39.9 |
| c2 | GIN | 57.8 / 55.8 | 77.8 / 86.9 | 46.0 / 41.1 | 53.3 / 49.5 |
| c2 | GATv2 | 39.5 / 50.6 | 40.3 / 70.2 | 38.7 / 39.6 | 38.0 / 45.2 |
| c2 | Transformer | 57.6 / 62.1 | 76.4 / 86.2 | 46.3 / 48.5 | 53.9 / 56.1 |
| c2 | PNA | 58.3 / 64.9 | 79.9 / 87.6 | 45.9 / 51.6 | 54.2 / 61.2 |
| c3 | GIN | 46.2 / 55.1 | 61.3 / 81.9 | 37.1 / 41.5 | 41.5 / 48.9 |
| c3 | GATv2 | 44.6 / 51.6 | 52.9 / 65.8 | 38.6 / 42.4 | 38.8 / 45.1 |
| c3 | Transformer | 43.6 / 51.1 | 51.0 / 63.5 | 38.0 / 42.7 | 38.0 / 44.3 |
| c3 | PNA | 50.4 / 58.1 | 67.4 / 83.0 | 40.2 / 44.6 | 44.5 / 51.5 |
| c4 | GIN | 57.5 / 61.0 | 78.1 / 86.7 | 45.5 / 47.0 | 55.0 / 55.5 |
| c4 | GATv2 | 50.2 / 56.9 | 62.4 / 78.6 | 42.0 / 44.5 | 46.7 / 51.0 |
| c4 | Transformer | 59.4 / 64.5 | 81.5 / 89.5 | 46.8 / 50.5 | 58.8 / 59.2 |
| c4 | PNA | 59.7 / 64.8 | 77.1 / 82.6 | 48.8 / 53.2 | 59.6 / 61.3 |
| c5 | GIN | 56.8 / 60.7 | 72.4 / 81.7 | 46.8 / 48.2 | 53.6 / 56.0 |
| c5 | GATv2 | 46.8 / 54.7 | 61.4 / 76.8 | 37.9 / 42.5 | 41.9 / 49.6 |
| c5 | Transformer | 56.5 / 62.5 | 73.8 / 82.1 | 45.8 / 50.5 | 54.4 / 57.8 |
| c5 | PNA | 58.9 / 64.8 | 77.2 / 81.8 | 47.6 / 53.7 | 57.5 / 61.3 |
| c6 | GIN | 53.1 / 52.7 | 77.9 / 74.0 | 40.3 / 40.9 | 49.8 / 46.2 |
| c6 | GATv2 | 39.2 / 42.7 | 56.7 / 49.8 | 30.0 / 37.3 | 31.5 / 33.4 |
| c6 | Transformer | 53.4 / 57.2 | 74.7 / 74.1 | 41.6 / 46.6 | 50.2 / 51.7 |
| c6 | PNA | 58.7 / 61.5 | 82.8 / 76.7 | 45.5 / 51.3 | 56.3 / 58.3 |
| c7 | GIN | 27.2 / 32.2 | 61.3 / 43.1 | 17.5 / 25.7 | 23.7 / 23.8 |
| c7 | GATv2 | 21.9 / 25.0 | 33.8 / 27.9 | 16.2 / 22.6 | 14.1 / 16.3 |
| c7 | Transformer | 22.4 / 24.9 | 31.3 / 26.5 | 17.4 / 23.6 | 14.6 / 17.0 |
| c7 | PNA | 32.7 / 41.1 | 73.9 / 59.5 | 21.0 / 31.4 | 29.4 / 33.6 |

### Section 3: parameter-matched grid

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN (304) | 40.8 / 46.6 | 44.9 / 62.1 | 37.4 / 37.2 | 36.7 / 39.1 |
| c1 | GATv2 (304) | 36.1 / 45.9 | 39.3 / 67.6 | 33.4 / 34.8 | 32.6 / 38.2 |
| c1 | Transformer (236) | 36.0 / 41.9 | 46.8 / 64.5 | 29.3 / 31.1 | 30.1 / 34.5 |
| c2 | GIN (304) | 55.0 / 59.4 | 67.5 / 82.0 | 46.4 / 46.6 | 52.2 / 53.2 |
| c2 | GATv2 (304) | 40.2 / 51.5 | 37.9 / 68.2 | 42.7 / 41.4 | 40.1 / 45.6 |
| c2 | Transformer (236) | 55.7 / 61.5 | 70.1 / 83.4 | 46.2 / 48.7 | 53.5 / 55.3 |
| c3 | GIN (304) | 47.0 / 54.3 | 55.9 / 74.6 | 40.5 / 42.7 | 43.7 / 49.1 |
| c3 | GATv2 (304) | 45.7 / 52.4 | 57.7 / 70.6 | 37.8 / 41.6 | 39.9 / 46.4 |
| c3 | Transformer (236) | 45.0 / 52.0 | 60.6 / 72.0 | 35.8 / 40.7 | 38.9 / 45.3 |
| c4 | GIN (304) | 58.4 / 61.7 | 69.6 / 81.8 | 50.2 / 49.5 | 57.9 / 56.8 |
| c4 | GATv2 (304) | 52.9 / 56.9 | 65.4 / 79.1 | 44.4 / 44.5 | 49.2 / 51.5 |
| c4 | Transformer (236) | 60.1 / 64.7 | 81.7 / 89.3 | 47.5 / 50.7 | 58.8 / 59.1 |
| c5 | GIN (304) | 56.7 / 61.3 | 77.6 / 83.2 | 44.7 / 48.5 | 52.3 / 55.7 |
| c5 | GATv2 (304) | 49.3 / 56.6 | 64.8 / 79.6 | 39.7 / 43.9 | 44.8 / 51.7 |
| c5 | Transformer (236) | 59.0 / 63.4 | 79.4 / 85.8 | 46.9 / 50.3 | 57.1 / 58.0 |
| c6 | GIN (304) | 53.2 / 54.2 | 74.6 / 66.0 | 41.4 / 46.0 | 49.8 / 49.1 |
| c6 | GATv2 (304) | 41.7 / 46.0 | 61.5 / 55.6 | 31.6 / 39.3 | 34.1 / 37.5 |
| c6 | Transformer (236) | 56.0 / 58.0 | 81.2 / 77.3 | 42.7 / 46.5 | 53.5 / 53.3 |
| c7 | GIN (304) | 30.0 / 31.4 | 64.9 / 41.3 | 19.5 / 25.3 | 26.6 / 24.9 |
| c7 | GATv2 (304) | 24.6 / 28.4 | 41.3 / 34.5 | 17.5 / 24.1 | 17.5 / 19.7 |
| c7 | Transformer (236) | 25.0 / 26.7 | 42.0 / 35.5 | 17.8 / 21.4 | 17.2 / 18.9 |

### Section 4: node encoding and tuned GFP

| Config | Operator | Variant | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|---|
| c4 | GIN | default | 57.5 / 61.0 | 78.1 / 86.7 | 45.5 / 47.0 | 55.0 / 55.5 |
| c4 | GIN | rwpe16 | 57.4 / 59.7 | 75.6 / 85.8 | 46.2 / 45.7 | 55.6 / 54.6 |
| c4 | GIN | tuned GFP | 57.4 / 59.8 | 72.7 / 85.8 | 47.4 / 45.9 | 55.1 / 52.8 |
| c4 | GATv2 | default | 50.2 / 56.9 | 62.4 / 78.6 | 42.0 / 44.5 | 46.7 / 51.0 |
| c4 | GATv2 | rwpe16 | 49.4 / 56.8 | 59.8 / 75.3 | 42.1 / 45.6 | 45.8 / 51.6 |
| c4 | GATv2 | tuned GFP | 46.4 / 58.5 | 50.1 / 80.9 | 43.2 / 45.8 | 44.0 / 53.4 |
| c4 | Transformer | default | 59.4 / 64.5 | 81.5 / 89.5 | 46.8 / 50.5 | 58.8 / 59.2 |
| c4 | Transformer | rwpe16 | 58.6 / 63.0 | 82.8 / 88.1 | 45.4 / 49.1 | 56.4 / 58.4 |
| c4 | Transformer | tuned GFP | 59.3 / 64.2 | 77.6 / 85.3 | 48.0 / 51.5 | 58.4 / 59.2 |
| c4 | PNA | default | 59.7 / 64.8 | 77.1 / 82.6 | 48.8 / 53.2 | 59.6 / 61.3 |
| c4 | PNA | rwpe16 | 60.8 / 63.9 | 84.2 / 86.9 | 47.6 / 50.5 | 60.5 / 59.6 |
| c4 | PNA | tuned GFP | 58.6 / 65.3 | 78.7 / 85.7 | 46.7 / 52.7 | 56.0 / 60.0 |
| c5 | GIN | default | 56.8 / 60.7 | 72.4 / 81.7 | 46.8 / 48.2 | 53.6 / 56.0 |
| c5 | GIN | rwpe16 | 57.6 / 61.3 | 81.5 / 86.8 | 44.5 / 47.4 | 53.7 / 55.9 |
| c5 | GIN | tuned GFP | 52.2 / 61.2 | 56.7 / 76.2 | 48.3 / 51.1 | 51.4 / 55.6 |
| c5 | GATv2 | default | 46.8 / 54.7 | 61.4 / 76.8 | 37.9 / 42.5 | 41.9 / 49.6 |
| c5 | GATv2 | rwpe16 | 49.0 / 56.9 | 63.6 / 77.6 | 39.8 / 44.9 | 43.6 / 51.4 |
| c5 | GATv2 | tuned GFP | 46.2 / 59.8 | 50.9 / 78.9 | 42.2 / 48.2 | 44.1 / 53.7 |
| c5 | Transformer | default | 56.5 / 62.5 | 73.8 / 82.1 | 45.8 / 50.5 | 54.4 / 57.8 |
| c5 | Transformer | rwpe16 | 57.4 / 62.3 | 75.1 / 80.4 | 46.5 / 50.8 | 55.2 / 57.3 |
| c5 | Transformer | tuned GFP | 58.0 / 63.5 | 79.5 / 86.2 | 45.7 / 50.3 | 55.1 / 59.0 |
| c5 | PNA | default | 58.9 / 64.8 | 77.2 / 81.8 | 47.6 / 53.7 | 57.5 / 61.3 |
| c5 | PNA | rwpe16 | 58.2 / 65.0 | 79.5 / 84.7 | 45.9 / 52.7 | 54.6 / 61.2 |
| c5 | PNA | tuned GFP | 60.2 / 64.9 | 84.4 / 85.8 | 46.8 / 52.1 | 57.8 / 60.7 |

### Section 5: reverse message passing, port numbers, ego IDs

| Step | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| 0 none | GIN | 55.5 / 56.8 | 72.4 / 84.1 | 45.0 / 42.9 | 50.5 / 51.6 |
| 0 none | GATv2 | 40.4 / 50.4 | 42.6 / 75.5 | 38.5 / 37.8 | 37.9 / 44.3 |
| 0 none | Transformer | 57.6 / 61.0 | 76.0 / 87.1 | 46.4 / 47.0 | 54.7 / 55.9 |
| 0 none | PNA | 60.5 / 63.5 | 86.7 / 88.7 | 46.4 / 49.4 | 57.1 / 60.0 |
| 1 port numbers | GIN | 55.3 / 58.4 | 70.5 / 81.6 | 45.5 / 45.5 | 49.9 / 51.5 |
| 1 port numbers | GATv2 | 44.2 / 51.9 | 60.6 / 80.3 | 34.7 / 38.4 | 39.1 / 47.4 |
| 1 port numbers | Transformer | 56.5 / 63.2 | 71.7 / 84.7 | 46.7 / 50.5 | 53.6 / 58.1 |
| 1 port numbers | PNA | 58.4 / 65.0 | 84.1 / 88.3 | 44.8 / 51.5 | 54.1 / 60.2 |
| 2 ego IDs | GIN | 55.3 / 60.5 | 72.5 / 83.6 | 44.7 / 47.4 | 50.9 / 55.0 |
| 2 ego IDs | GATv2 | 44.3 / 54.1 | 52.8 / 78.7 | 38.1 / 41.2 | 40.1 / 47.0 |
| 2 ego IDs | Transformer | 55.7 / 63.6 | 69.0 / 84.3 | 46.6 / 51.0 | 53.0 / 58.8 |
| 2 ego IDs | PNA | 59.9 / 64.6 | 84.8 / 87.9 | 46.3 / 51.1 | 57.2 / 61.9 |
| 3 reverse MP | GIN | 59.0 / 58.5 | 83.7 / 86.0 | 45.6 / 44.3 | 55.0 / 52.8 |
| 3 reverse MP | GATv2 | 40.8 / 51.2 | 38.7 / 72.7 | 43.2 / 39.5 | 41.4 / 46.5 |
| 3 reverse MP | Transformer | 58.4 / 62.6 | 75.9 / 85.1 | 47.4 / 49.5 | 55.9 / 57.2 |
| 3 reverse MP | PNA | 57.6 / 66.6 | 80.2 / 89.8 | 44.9 / 52.9 | 54.7 / 61.6 |
| 4 reverse MP + port numbers | GIN | 55.8 / 59.5 | 75.6 / 79.3 | 44.2 / 47.7 | 50.5 / 54.3 |
| 4 reverse MP + port numbers | GATv2 | 47.4 / 55.5 | 54.1 / 78.2 | 42.2 / 43.1 | 44.1 / 50.8 |
| 4 reverse MP + port numbers | Transformer | 59.7 / 65.0 | 80.4 / 84.0 | 47.5 / 53.0 | 57.2 / 60.2 |
| 4 reverse MP + port numbers | PNA | 62.0 / 67.0 | 90.0 / 89.1 | 47.2 / 53.7 | 59.3 / 62.2 |
| 5 all three | GIN | 56.5 / 60.0 | 75.1 / 81.1 | 45.3 / 47.6 | 52.6 / 55.7 |
| 5 all three | GATv2 | 51.4 / 61.3 | 61.8 / 80.0 | 44.0 / 49.6 | 46.4 / 54.9 |
| 5 all three | Transformer | 60.2 / 66.7 | 82.6 / 85.9 | 47.4 / 54.5 | 57.5 / 62.6 |
| 5 all three | PNA | 58.9 / 66.1 | 78.9 / 85.4 | 47.0 / 53.9 | 55.0 / 63.0 |

### Section 6: GraphGPS test

| Config | Local operator | Node encoding | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|---|
| c2 | GIN | none | 57.8 / 59.1 | 79.3 / 85.9 | 45.5 / 45.0 | 52.8 / 53.3 |
| c2 | GIN | rwpe16 | 54.9 / 58.2 | 73.9 / 81.5 | 43.7 / 45.3 | 48.2 / 52.9 |
| c2 | PNA | none | 53.5 / 63.2 | 63.6 / 80.1 | 46.2 / 52.1 | 51.8 / 58.9 |
| c2 | PNA | rwpe16 | 56.4 / 64.1 | 74.1 / 83.9 | 45.6 / 51.8 | 52.8 / 59.3 |
| c4 | GIN | none | 56.7 / 61.8 | 73.0 / 83.9 | 46.3 / 49.0 | 54.3 / 56.2 |
| c4 | GIN | rwpe16 | 55.2 / 61.7 | 69.0 / 80.8 | 46.1 / 49.9 | 52.1 / 56.5 |
| c4 | PNA | none | 60.6 / 64.0 | 83.2 / 85.7 | 47.7 / 51.1 | 61.0 / 59.3 |
| c4 | PNA | rwpe16 | 60.8 / 64.5 | 84.4 / 87.2 | 47.5 / 51.2 | 61.5 / 60.3 |

### Section 7: GATv2 without added self-loops

| Config | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| c1 | 34.4 / 41.6 | 38.8 / 58.4 | 31.0 / 32.3 | 29.4 / 33.2 |
| c2 | 41.1 / 47.2 | 43.8 / 64.8 | 38.7 / 37.2 | 38.5 / 42.3 |
| c3 | 44.9 / 51.6 | 58.2 / 69.5 | 36.5 / 41.0 | 38.9 / 44.5 |
| c4 | 49.4 / 55.4 | 61.7 / 75.5 | 41.2 / 43.8 | 45.7 / 49.6 |
| c5 | 45.5 / 53.8 | 55.6 / 70.1 | 38.5 / 43.6 | 41.0 / 47.9 |
| c6 | 39.3 / 42.7 | 61.8 / 55.7 | 28.9 / 34.6 | 32.3 / 33.9 |
| c7 | 21.8 / 23.8 | 36.8 / 31.9 | 15.5 / 18.9 | 14.1 / 15.5 |

### Section 8: Elliptic++ GNN grid

Its LightGBM table above already shows all three splits.

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 79.7 / 65.7 | 85.5 / 88.5 | 74.7 / 52.2 | 87.8 / 76.9 |
| c1 | GATv2 | 73.4 / 63.5 | 79.8 / 85.5 | 68.0 / 50.5 | 75.6 / 66.8 |
| c1 | Transformer | 65.0 / 61.8 | 57.0 / 72.3 | 75.5 / 54.0 | 72.7 / 64.4 |
| c1 | PNA | 73.5 / 64.4 | 69.4 / 79.9 | 78.2 / 54.0 | 84.6 / 65.9 |
| c2 | GIN | 83.6 / 71.5 | 79.1 / 89.2 | 88.6 / 59.7 | 94.4 / 72.0 |
| c2 | GATv2 | 70.7 / 63.5 | 71.4 / 83.6 | 69.9 / 51.2 | 74.3 / 66.5 |
| c2 | Transformer | 83.8 / 71.1 | 82.7 / 90.2 | 84.9 / 58.6 | 92.7 / 72.1 |
| c2 | PNA | 89.4 / 72.3 | 93.6 / 95.2 | 85.6 / 58.3 | 95.8 / 72.9 |
| c3 | GIN | 85.8 / 82.2 | 89.4 / 94.2 | 82.4 / 72.9 | 92.5 / 84.5 |
| c3 | GATv2 | 83.9 / 82.1 | 83.8 / 92.3 | 84.0 / 73.9 | 90.9 / 83.5 |
| c3 | Transformer | 84.7 / 81.6 | 89.0 / 94.6 | 80.8 / 71.8 | 91.2 / 83.6 |
| c3 | PNA | 83.5 / 66.7 | 84.5 / 84.1 | 82.5 / 55.3 | 91.3 / 72.7 |
| c4 | GIN | 85.0 / 70.1 | 84.9 / 89.2 | 85.2 / 57.7 | 92.5 / 70.6 |
| c4 | GATv2 | 84.3 / 81.7 | 86.1 / 93.3 | 82.6 / 72.7 | 90.8 / 83.5 |
| c4 | Transformer | 78.9 / 72.1 | 68.1 / 74.9 | 93.8 / 69.5 | 95.4 / 80.6 |
| c4 | PNA | 82.1 / 78.9 | 72.6 / 80.5 | 94.3 / 77.4 | 96.1 / 82.1 |
| c5 | GIN | 88.5 / 72.2 | 91.2 / 95.5 | 86.0 / 58.0 | 94.8 / 72.8 |
| c5 | GATv2 | 84.0 / 81.8 | 85.3 / 93.0 | 82.8 / 73.1 | 90.9 / 83.7 |
| c5 | Transformer | 86.5 / 83.5 | 84.8 / 91.9 | 88.2 / 76.5 | 94.6 / 85.7 |
| c5 | PNA | 87.6 / 72.1 | 88.3 / 90.8 | 86.9 / 59.8 | 95.2 / 75.1 |
| c6 | GIN | 88.1 / 71.7 | 89.6 / 94.0 | 86.6 / 58.0 | 95.2 / 72.2 |
| c6 | GATv2 | 82.6 / 80.6 | 85.1 / 92.8 | 80.2 / 71.2 | 89.2 / 82.5 |
| c6 | Transformer | 82.4 / 81.4 | 76.8 / 87.2 | 88.8 / 76.3 | 93.1 / 82.9 |
| c6 | PNA | 89.0 / 72.3 | 90.2 / 91.1 | 87.9 / 59.9 | 95.8 / 73.3 |
| c7 | GIN | 83.5 / 81.1 | 86.5 / 90.8 | 80.8 / 73.3 | 91.0 / 83.8 |
| c7 | GATv2 | 82.1 / 80.5 | 85.1 / 93.2 | 79.2 / 70.8 | 88.4 / 82.4 |
| c7 | Transformer | 82.7 / 80.7 | 83.9 / 92.1 | 81.5 / 71.9 | 89.3 / 82.5 |
| c7 | PNA | 81.3 / 65.9 | 82.3 / 82.1 | 80.4 / 55.1 | 89.2 / 72.2 |

### Section 9: transductive setting

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 41.3 / 48.0 | 44.2 / 67.5 | 38.7 / 37.2 | 38.3 / 40.4 |
| c1 | GATv2 | 35.7 / 43.0 | 42.7 / 61.3 | 30.6 / 33.1 | 30.2 / 36.0 |
| c1 | Transformer | 35.0 / 42.2 | 40.9 / 58.3 | 30.6 / 33.1 | 29.7 / 34.6 |
| c1 | PNA | 43.1 / 51.6 | 46.1 / 71.9 | 40.4 / 40.2 | 39.7 / 43.2 |
| c2 | GIN | 53.4 / 59.4 | 65.1 / 82.1 | 45.3 / 46.5 | 47.5 / 52.6 |
| c2 | GATv2 | 35.9 / 50.5 | 32.7 / 67.6 | 39.7 / 40.3 | 36.7 / 45.1 |
| c2 | Transformer | 55.5 / 62.4 | 67.4 / 83.8 | 47.1 / 49.7 | 54.1 / 56.7 |
| c2 | PNA | 58.2 / 64.3 | 74.7 / 87.3 | 47.7 / 50.8 | 55.6 / 59.2 |
| c3 | GIN | 48.7 / 55.5 | 64.1 / 82.4 | 39.3 / 41.9 | 44.3 / 49.5 |
| c3 | GATv2 | 45.2 / 52.4 | 55.2 / 67.7 | 38.3 / 42.8 | 39.3 / 45.7 |
| c3 | Transformer | 44.3 / 51.6 | 54.8 / 67.9 | 37.2 / 41.6 | 38.2 / 44.5 |
| c3 | PNA | 47.4 / 55.3 | 63.4 / 82.0 | 37.9 / 41.7 | 43.0 / 48.9 |
| c4 | GIN | 58.4 / 60.8 | 81.9 / 87.2 | 45.4 / 46.7 | 56.3 / 55.0 |
| c4 | GATv2 | 52.5 / 58.6 | 71.4 / 81.4 | 41.5 / 45.7 | 47.4 / 52.2 |
| c4 | Transformer | 57.9 / 63.4 | 77.1 / 86.4 | 46.3 / 50.1 | 55.8 / 58.8 |
| c4 | PNA | 57.9 / 63.7 | 74.4 / 83.9 | 47.5 / 51.4 | 56.1 / 59.8 |
| c5 | GIN | 55.4 / 62.5 | 69.1 / 81.1 | 46.2 / 50.8 | 51.5 / 57.3 |
| c5 | GATv2 | 48.2 / 56.5 | 62.7 / 76.7 | 39.2 / 44.7 | 43.3 / 51.5 |
| c5 | Transformer | 56.8 / 64.1 | 72.2 / 81.9 | 46.8 / 52.7 | 55.3 / 59.0 |
| c5 | PNA | 58.4 / 63.6 | 71.9 / 81.5 | 49.2 / 52.1 | 58.1 / 59.9 |
| c6 | GIN | 51.7 / 53.0 | 71.4 / 68.2 | 40.6 / 43.3 | 47.2 / 47.1 |
| c6 | GATv2 | 39.7 / 45.2 | 56.3 / 52.0 | 30.7 / 40.0 | 31.4 / 36.4 |
| c6 | Transformer | 53.9 / 57.0 | 72.4 / 71.9 | 42.9 / 47.2 | 50.4 / 52.0 |
| c6 | PNA | 56.4 / 60.5 | 75.7 / 77.0 | 44.9 / 49.8 | 53.8 / 57.3 |
| c7 | GIN | 27.8 / 34.8 | 64.5 / 48.5 | 17.7 / 27.2 | 24.3 / 28.5 |
| c7 | GATv2 | 22.6 / 26.4 | 39.7 / 31.4 | 15.8 / 22.7 | 15.3 / 17.6 |
| c7 | Transformer | 23.5 / 26.0 | 41.2 / 33.1 | 16.4 / 21.3 | 16.2 / 18.5 |
| c7 | PNA | 30.3 / 36.4 | 65.1 / 50.2 | 19.8 / 28.6 | 27.0 / 30.5 |

### Section 11: transductive with the later days

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 42.5 / 49.1 | 49.8 / 73.3 | 37.1 / 36.9 | 37.7 / 40.7 |
| c1 | GATv2 | 35.5 / 43.0 | 42.5 / 61.2 | 30.6 / 33.1 | 30.0 / 35.9 |
| c1 | Transformer | 29.7 / 42.6 | 25.2 / 49.6 | 36.3 / 37.3 | 30.3 / 35.0 |
| c1 | PNA | 40.1 / 51.6 | 39.4 / 71.0 | 40.7 / 40.6 | 39.0 / 44.5 |
| c2 | GIN | 54.0 / 60.2 | 68.8 / 83.4 | 44.4 / 47.0 | 47.2 / 53.3 |
| c2 | GATv2 | 38.4 / 51.9 | 37.8 / 69.3 | 39.1 / 41.5 | 37.2 / 46.3 |
| c2 | Transformer | 55.6 / 62.4 | 65.8 / 84.5 | 48.1 / 49.4 | 53.5 / 56.0 |
| c2 | PNA | 58.6 / 63.8 | 81.9 / 89.9 | 45.7 / 49.4 | 54.3 / 59.8 |
| c3 | GIN | 46.0 / 54.7 | 57.0 / 75.1 | 38.6 / 43.0 | 41.9 / 49.2 |
| c3 | GATv2 | 45.2 / 52.7 | 56.0 / 68.1 | 37.8 / 43.0 | 39.3 / 45.8 |
| c3 | Transformer | 44.4 / 52.1 | 55.1 / 68.3 | 37.1 / 42.1 | 38.4 / 44.6 |
| c3 | PNA | 44.5 / 52.3 | 65.8 / 83.2 | 33.6 / 38.1 | 40.1 / 47.2 |
| c4 | GIN | 59.2 / 60.4 | 76.3 / 82.5 | 48.4 / 47.6 | 58.7 / 55.2 |
| c4 | GATv2 | 51.6 / 58.9 | 68.9 / 82.0 | 41.3 / 45.9 | 47.6 / 52.7 |
| c4 | Transformer | 56.2 / 63.2 | 67.6 / 81.5 | 48.1 / 51.6 | 55.2 / 58.1 |
| c4 | PNA | 59.3 / 64.7 | 77.7 / 86.9 | 47.9 / 51.5 | 57.9 / 60.0 |
| c5 | GIN | 56.9 / 62.0 | 76.9 / 85.1 | 45.1 / 48.7 | 52.3 / 57.5 |
| c5 | GATv2 | 48.8 / 57.1 | 65.6 / 78.0 | 38.8 / 45.0 | 43.7 / 51.7 |
| c5 | Transformer | 57.7 / 64.7 | 80.5 / 88.7 | 45.0 / 50.9 | 55.1 / 60.1 |
| c5 | PNA | 59.2 / 64.5 | 80.1 / 85.2 | 46.9 / 51.9 | 57.0 / 60.6 |
| c6 | GIN | 52.1 / 52.6 | 72.6 / 69.3 | 40.7 / 42.4 | 47.8 / 46.5 |
| c6 | GATv2 | 39.1 / 44.1 | 56.5 / 51.1 | 29.9 / 38.7 | 30.4 / 35.0 |
| c6 | Transformer | 54.0 / 57.4 | 82.5 / 82.4 | 40.1 / 44.1 | 50.1 / 52.7 |
| c6 | PNA | 57.0 / 61.3 | 80.5 / 79.2 | 44.1 / 50.0 | 54.3 / 58.1 |
| c7 | GIN | 25.2 / 34.8 | 71.9 / 57.7 | 15.3 / 24.9 | 24.0 / 27.6 |
| c7 | GATv2 | 21.3 / 26.4 | 43.4 / 37.7 | 14.1 / 20.3 | 15.1 / 17.7 |
| c7 | Transformer | 23.7 / 26.4 | 41.7 / 34.6 | 16.5 / 21.3 | 16.2 / 18.6 |
| c7 | PNA | 28.4 / 36.6 | 59.5 / 47.6 | 18.6 / 29.8 | 24.6 / 30.9 |

### Section 12: transductive with a random split of the transactions

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 46.6 / 46.2 | 67.1 / 65.7 | 35.7 / 35.6 | 41.3 / 39.9 |
| c1 | GATv2 | 38.5 / 39.8 | 62.0 / 62.3 | 27.9 / 29.2 | 32.9 / 33.1 |
| c1 | Transformer | 38.3 / 39.7 | 57.9 / 59.1 | 28.6 / 29.9 | 32.5 / 32.1 |
| c1 | PNA | 47.9 / 47.7 | 72.7 / 72.8 | 35.7 / 35.5 | 42.5 / 41.0 |
| c2 | GIN | 60.0 / 58.7 | 85.8 / 86.5 | 46.1 / 44.5 | 56.3 / 53.4 |
| c2 | GATv2 | 45.9 / 47.4 | 69.7 / 72.4 | 34.2 / 35.2 | 41.8 / 41.4 |
| c2 | Transformer | 61.8 / 58.6 | 83.3 / 78.7 | 49.2 / 46.7 | 59.1 / 55.5 |
| c2 | PNA | 62.4 / 62.0 | 82.7 / 82.3 | 50.1 / 49.8 | 60.0 / 58.3 |
| c3 | GIN | 51.2 / 51.0 | 76.4 / 73.8 | 38.6 / 38.9 | 48.1 / 45.9 |
| c3 | GATv2 | 48.6 / 48.3 | 66.4 / 64.4 | 38.3 / 38.6 | 43.7 / 41.9 |
| c3 | Transformer | 47.3 / 47.6 | 67.8 / 67.5 | 36.3 / 36.7 | 42.8 / 41.2 |
| c3 | PNA | 51.8 / 52.8 | 83.6 / 82.4 | 37.5 / 38.8 | 48.7 / 46.7 |
| c4 | GIN | 63.6 / 61.3 | 86.6 / 83.4 | 50.2 / 48.5 | 62.4 / 55.4 |
| c4 | GATv2 | 56.5 / 54.0 | 77.4 / 73.8 | 44.5 / 42.6 | 52.7 / 47.8 |
| c4 | Transformer | 64.5 / 62.0 | 91.9 / 89.4 | 49.6 / 47.5 | 64.8 / 57.0 |
| c4 | PNA | 65.0 / 63.2 | 90.6 / 87.6 | 50.6 / 49.4 | 65.0 / 58.6 |
| c5 | GIN | 61.1 / 59.5 | 86.6 / 84.3 | 47.3 / 45.9 | 58.7 / 54.6 |
| c5 | GATv2 | 53.9 / 52.7 | 72.7 / 71.4 | 42.8 / 41.7 | 49.9 / 47.3 |
| c5 | Transformer | 61.8 / 61.4 | 88.0 / 86.8 | 47.6 / 47.5 | 60.4 / 56.4 |
| c5 | PNA | 64.5 / 63.1 | 88.6 / 85.7 | 50.8 / 49.9 | 62.7 / 58.8 |
| c6 | GIN | 56.2 / 54.5 | 75.8 / 73.8 | 44.7 / 43.3 | 52.2 / 47.4 |
| c6 | GATv2 | 43.1 / 42.6 | 56.2 / 56.4 | 34.9 / 34.2 | 36.0 / 32.8 |
| c6 | Transformer | 57.3 / 55.2 | 82.0 / 78.9 | 44.0 / 42.5 | 55.3 / 50.8 |
| c6 | PNA | 61.9 / 59.8 | 85.6 / 83.5 | 48.5 / 46.6 | 60.6 / 55.1 |
| c7 | GIN | 32.7 / 32.1 | 43.3 / 41.9 | 26.2 / 26.0 | 27.2 / 25.0 |
| c7 | GATv2 | 26.6 / 24.8 | 34.9 / 33.1 | 21.5 / 19.8 | 18.2 / 16.3 |
| c7 | Transformer | 27.9 / 25.6 | 33.8 / 32.4 | 23.8 / 21.1 | 20.6 / 17.6 |
| c7 | PNA | 39.5 / 38.6 | 59.1 / 58.3 | 29.7 / 28.9 | 34.3 / 30.6 |

### Section 13: transductive with a random split of the laundering attempts

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 44.3 / 47.4 | 60.6 / 65.0 | 34.9 / 37.2 | 37.8 / 41.9 |
| c1 | GATv2 | 37.8 / 41.6 | 57.9 / 62.2 | 28.1 / 31.2 | 30.7 / 35.4 |
| c1 | Transformer | 37.0 / 41.5 | 56.3 / 63.2 | 27.5 / 30.8 | 30.7 / 35.1 |
| c1 | PNA | 47.8 / 54.6 | 71.3 / 78.3 | 36.0 / 41.9 | 41.1 / 46.6 |
| c2 | GIN | 58.3 / 62.3 | 83.5 / 86.2 | 44.7 / 48.7 | 54.1 / 57.3 |
| c2 | GATv2 | 42.9 / 49.1 | 54.9 / 62.2 | 35.3 / 40.5 | 38.7 / 44.7 |
| c2 | Transformer | 58.8 / 63.5 | 79.2 / 80.9 | 46.8 / 52.3 | 56.4 / 59.6 |
| c2 | PNA | 61.7 / 65.7 | 84.6 / 84.9 | 48.5 / 53.6 | 58.8 / 62.1 |
| c3 | GIN | 49.5 / 53.9 | 77.6 / 79.9 | 36.3 / 40.6 | 45.7 / 49.6 |
| c3 | GATv2 | 46.1 / 50.5 | 64.9 / 69.5 | 35.8 / 39.6 | 40.7 / 45.6 |
| c3 | Transformer | 45.2 / 50.1 | 58.3 / 63.2 | 36.9 / 41.4 | 39.5 / 44.3 |
| c3 | PNA | 49.3 / 53.8 | 71.2 / 74.2 | 37.7 / 42.2 | 44.8 / 50.2 |
| c4 | GIN | 61.7 / 62.6 | 88.0 / 87.0 | 47.5 / 48.8 | 61.4 / 56.8 |
| c4 | GATv2 | 53.2 / 55.1 | 73.0 / 74.8 | 41.9 / 43.6 | 49.4 / 51.5 |
| c4 | Transformer | 63.2 / 64.3 | 89.1 / 87.6 | 49.0 / 50.9 | 62.7 / 60.6 |
| c4 | PNA | 62.4 / 65.1 | 88.6 / 88.8 | 48.2 / 51.5 | 61.3 / 61.8 |
| c5 | GIN | 58.7 / 62.7 | 84.0 / 84.6 | 45.1 / 49.8 | 55.7 / 57.8 |
| c5 | GATv2 | 49.6 / 53.9 | 65.6 / 68.4 | 39.8 / 44.4 | 45.5 / 49.7 |
| c5 | Transformer | 59.9 / 63.9 | 84.5 / 85.2 | 46.4 / 51.2 | 58.1 / 60.1 |
| c5 | PNA | 61.7 / 65.4 | 84.9 / 84.5 | 48.5 / 53.4 | 60.3 / 62.8 |
| c6 | GIN | 52.2 / 56.2 | 76.3 / 79.1 | 39.7 / 43.5 | 49.2 / 50.6 |
| c6 | GATv2 | 40.8 / 44.2 | 53.2 / 57.5 | 33.1 / 35.9 | 33.4 / 36.5 |
| c6 | Transformer | 55.5 / 59.5 | 79.1 / 81.7 | 42.8 / 46.8 | 52.8 / 55.2 |
| c6 | PNA | 58.9 / 63.2 | 77.0 / 80.7 | 47.7 / 52.0 | 57.2 / 59.4 |
| c7 | GIN | 29.9 / 31.9 | 35.8 / 39.1 | 25.7 / 26.9 | 24.8 / 24.8 |
| c7 | GATv2 | 22.1 / 24.6 | 24.9 / 29.4 | 19.8 / 21.1 | 14.3 / 14.5 |
| c7 | Transformer | 22.9 / 25.6 | 27.0 / 32.5 | 19.9 / 21.1 | 15.3 / 15.3 |
| c7 | PNA | 35.2 / 38.1 | 43.6 / 48.0 | 29.6 / 31.6 | 29.8 / 30.6 |

### Section 15: transductive with a split by community

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 50.7 / 42.1 | 71.1 / 66.3 | 39.4 / 30.9 | 46.0 / 35.1 |
| c1 | GATv2 | 42.0 / 39.5 | 56.0 / 56.9 | 33.6 / 30.2 | 37.3 / 30.0 |
| c1 | Transformer | 39.2 / 39.0 | 61.6 / 63.4 | 28.7 / 28.2 | 35.2 / 30.6 |
| c1 | PNA | 52.9 / 43.5 | 76.7 / 70.7 | 40.3 / 31.4 | 47.1 / 36.7 |
| c2 | GIN | 64.1 / 53.0 | 85.1 / 78.6 | 51.4 / 40.0 | 60.8 / 44.9 |
| c2 | GATv2 | 50.8 / 42.5 | 68.5 / 65.0 | 40.3 / 31.6 | 46.9 / 35.9 |
| c2 | Transformer | 64.9 / 54.7 | 82.7 / 79.1 | 53.4 / 41.8 | 63.3 / 49.2 |
| c2 | PNA | 66.4 / 56.4 | 84.3 / 81.6 | 54.8 / 43.0 | 65.6 / 50.3 |
| c3 | GIN | 55.5 / 47.2 | 75.3 / 70.7 | 43.9 / 35.4 | 53.0 / 41.0 |
| c3 | GATv2 | 50.7 / 44.3 | 67.2 / 63.5 | 40.7 / 34.0 | 46.7 / 37.8 |
| c3 | Transformer | 50.2 / 43.9 | 62.2 / 58.9 | 42.0 / 34.9 | 46.0 / 37.2 |
| c3 | PNA | 57.7 / 47.7 | 80.2 / 72.9 | 45.0 / 35.5 | 53.6 / 42.0 |
| c4 | GIN | 67.1 / 55.0 | 85.1 / 79.7 | 55.4 / 42.0 | 67.5 / 47.6 |
| c4 | GATv2 | 59.6 / 48.5 | 80.0 / 75.2 | 47.5 / 35.8 | 57.2 / 41.9 |
| c4 | Transformer | 67.3 / 56.6 | 91.5 / 88.1 | 53.2 / 41.7 | 69.2 / 50.1 |
| c4 | PNA | 68.0 / 57.4 | 84.9 / 80.3 | 56.6 / 44.7 | 69.7 / 51.8 |
| c5 | GIN | 65.0 / 54.5 | 85.0 / 79.3 | 52.6 / 41.6 | 62.7 / 47.7 |
| c5 | GATv2 | 56.2 / 47.2 | 73.7 / 67.5 | 45.4 / 36.2 | 53.4 / 41.4 |
| c5 | Transformer | 65.5 / 55.3 | 85.8 / 82.2 | 52.9 / 41.7 | 64.3 / 49.3 |
| c5 | PNA | 67.0 / 57.4 | 87.9 / 85.4 | 54.1 / 43.2 | 66.1 / 51.6 |
| c6 | GIN | 58.1 / 46.0 | 74.4 / 65.4 | 47.6 / 35.5 | 54.3 / 38.4 |
| c6 | GATv2 | 46.8 / 37.6 | 58.6 / 50.9 | 38.9 / 29.8 | 39.7 / 29.1 |
| c6 | Transformer | 60.3 / 50.3 | 76.2 / 70.9 | 49.9 / 39.0 | 59.0 / 44.2 |
| c6 | PNA | 65.8 / 55.1 | 86.0 / 80.4 | 53.3 / 41.9 | 65.2 / 48.7 |
| c7 | GIN | 37.3 / 28.4 | 42.7 / 36.1 | 33.1 / 23.4 | 32.9 / 20.5 |
| c7 | GATv2 | 27.2 / 21.7 | 28.2 / 24.8 | 26.2 / 19.4 | 20.4 / 11.6 |
| c7 | Transformer | 27.4 / 22.2 | 28.2 / 25.2 | 26.6 / 19.8 | 20.6 / 12.9 |
| c7 | PNA | 42.6 / 32.9 | 56.5 / 52.9 | 34.1 / 23.9 | 37.1 / 26.3 |

### Section 17: LightGBM on the four splits

Mean ± standard deviation over the five seeds. The model is fitted on train only, so validation is held out.

| Split | Scored on | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| Temporal | train | 63.3 ± 0.7 | 87.7 ± 2.3 | 49.5 ± 1.5 | 66.8 ± 0.2 |
| | validation | 59.4 ± 0.4 | 79.4 ± 3.5 | 47.5 ± 1.0 | 55.1 ± 0.7 |
| Random transactions | train | 65.4 ± 0.5 | 88.3 ± 2.0 | 51.9 ± 1.1 | 68.6 ± 0.4 |
| | validation | 54.6 ± 0.3 | 78.2 ± 3.3 | 42.0 ± 0.9 | 49.5 ± 0.1 |
| Random attempts | train | 64.5 ± 0.7 | 83.8 ± 2.2 | 52.5 ± 1.6 | 67.1 ± 0.5 |
| | validation | 59.3 ± 0.5 | 78.0 ± 1.9 | 47.8 ± 1.0 | 54.7 ± 0.3 |
| Communities | train | 69.3 ± 0.4 | 86.5 ± 2.4 | 57.8 ± 0.8 | 72.4 ± 1.0 |
| | validation | 51.2 ± 0.6 | 75.0 ± 1.8 | 38.9 ± 1.1 | 44.5 ± 0.3 |

## 15. Transductive with a split by community

`outputs/train/<model>/<run>_transductive_later-days_split-communities/`. The accounts are grouped into communities
(Louvain, `EXPERIMENTS.md` "Transductive with a split by community"); every community goes whole to training,
validation or test, and a transaction is scored in the split of its sender. Graph, features and later days as in
sections 11 to 13. Scored transactions per split: 2,909,545 / 1,070,156 / 1,097,536; laundering 2,659 / 1,085 / 778
(0.091% / 0.101% / 0.071%). Message passing still runs over all edges, also the 207,169 that link accounts of two
splits. Laundering crosses splits far more often than licit transactions do: 284 of the 778 test laundering
transactions go to an account of another split, against 39,416 of the 1,096,758 licit ones.

Test PR-AUC, change against section 13 in brackets:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 37.3 (−3.7) | 34.4 (−0.4) | 32.6 (−1.8) | 41.0 (−5.5) |
| c2 | base | base | 47.4 (−8.1) | 38.1 (−5.2) | 51.2 (−6.7) | 54.4 (−6.0) |
| c3 | none | base + GFP | 42.8 (−5.8) | 38.6 (−6.0) | 37.7 (−5.5) | 45.2 (−3.7) |
| c4 | base + GFP | base + GFP | 48.8 (−7.5) | 43.5 (−6.4) | 51.7 (−8.4) | 54.1 (−6.6) |
| c5 | base | base + GFP | 48.3 (−8.2) | 42.7 (−6.2) | 50.8 (−8.2) | 55.0 (−5.8) |
| c6 | base | GFP | 40.1 (−11.8) | 28.9 (−10.5) | 45.4 (−8.7) | 52.6 (−6.9) |
| c7 | none | GFP | 18.9 (−8.0) | 10.2 (−10.0) | 10.5 (−10.1) | 26.0 (−6.9) |

- Every run scores lower than in section 13 (28 of 28, by 0.4 to 11.8 points); mean change GIN −7.6, GATv2 −6.4,
  Transformer −7.1, PNA −5.9.
- Not like for like: the test split holds less laundering (0.071% against 0.093%), and less of it belongs to an
  attempt (410 of 778, 52.7%, against 565 of 948, 59.6%). Both lower PR-AUC and recall with the same model.
- PNA is the best operator on every configuration; the best run is PNA c5 (55.0).
- Training scores above validation and test in all 28 runs (PNA c2 PR-AUC: 65.6 / 50.3 / 54.4); in section 13 the
  three were alike (58.8 / 62.1 / 60.4).

Test laundering transactions by attempt and by the split of the receiving account (c2; caught = score at or above
the validation threshold):

| | Transactions | Caught GIN | Caught PNA |
|---|---|---|---|
| In an attempt, receiver in test | 174 | 83.9 | 89.1 |
| In an attempt, receiver in training or validation | 236 | 79.7 | 87.7 |
| In no attempt, receiver in test | 320 | 0.0 | 1.9 |
| In no attempt, receiver in training or validation | 48 | 2.1 | 0.0 |

- Attempt transactions are caught as often as in section 13: over the 28 runs the share caught changes by +0.2 on
  average (−8.5 to +12.3); on c2, GIN 81.5 against 78.6, PNA 88.3 against 86.0. A model trained on other
  communities still finds the attempts of the test communities.
- Within attempts, a receiver in another split makes little difference. Laundering that leaves the test split is
  caught more often in every run only because more of it belongs to an attempt (236 of 284, against 174 of 494).
- Laundering outside every attempt is almost never caught (at most 2.4% in any run), as with the random splits.

All four metrics:

| Config | Operator | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| c1 | GIN | 45.0 | 69.0 | 33.4 | 37.3 |
| c1 | GATv2 | 42.4 | 56.7 | 33.8 | 34.4 |
| c1 | Transformer | 40.8 | 63.6 | 30.1 | 32.6 |
| c1 | PNA | 49.8 | 75.1 | 37.3 | 41.0 |
| c2 | GIN | 54.7 | 75.1 | 43.1 | 47.4 |
| c2 | GATv2 | 44.7 | 60.4 | 35.5 | 38.1 |
| c2 | Transformer | 57.2 | 78.5 | 45.0 | 51.2 |
| c2 | PNA | 59.5 | 80.0 | 47.3 | 54.4 |
| c3 | GIN | 49.1 | 72.9 | 37.0 | 42.8 |
| c3 | GATv2 | 45.2 | 61.2 | 35.9 | 38.6 |
| c3 | Transformer | 43.1 | 52.6 | 36.5 | 37.7 |
| c3 | PNA | 50.6 | 77.1 | 37.7 | 45.2 |
| c4 | GIN | 55.6 | 80.7 | 42.4 | 48.8 |
| c4 | GATv2 | 49.3 | 72.4 | 37.4 | 43.5 |
| c4 | Transformer | 57.7 | 87.9 | 42.9 | 51.7 |
| c4 | PNA | 58.0 | 74.9 | 47.3 | 54.1 |
| c5 | GIN | 54.1 | 75.1 | 42.3 | 48.3 |
| c5 | GATv2 | 48.3 | 65.9 | 38.2 | 42.7 |
| c5 | Transformer | 56.0 | 78.5 | 43.6 | 50.8 |
| c5 | PNA | 60.0 | 84.2 | 46.7 | 55.0 |
| c6 | GIN | 47.2 | 63.6 | 37.5 | 40.1 |
| c6 | GATv2 | 36.8 | 48.4 | 29.7 | 28.9 |
| c6 | Transformer | 50.4 | 68.4 | 40.0 | 45.4 |
| c6 | PNA | 57.7 | 80.5 | 45.0 | 52.6 |
| c7 | GIN | 26.4 | 31.2 | 22.9 | 18.9 |
| c7 | GATv2 | 19.6 | 19.1 | 20.2 | 10.2 |
| c7 | Transformer | 20.3 | 20.1 | 20.6 | 10.5 |
| c7 | PNA | 32.3 | 42.5 | 26.1 | 26.0 |

## 16. Explanations: SHAP for LightGBM, GNNExplainer for the GNNs

`outputs/explanations/<model>/<run>/seed-42/`, tables and pictures in `notebooks/explanations_results.ipynb`. Library
methods only (README, "Explanations"); nothing is trained. Every model is explained on the same transactions: the test
transactions of the laundering attempts of two or more transactions. One seed (42), so the values are preliminary. SHAP
values are in log-odds, GNNExplainer weights lie between 0 and 1; neither is in percent.

| Split | Explained transactions | Attempts |
|---|---|---|
| Time split (inductive, inductive with the later days, transductive with the later days) | 669 | 168 |
| Random split of the transactions | 518 | 218 |
| Random split of the attempts | 558 | 71 |
| Split by communities | 410 | 135 |

**LightGBM: which columns drive the score.** Mean absolute SHAP value per column over the 669 transactions, added up per
group of columns. Three models: on the baseline columns, on the GFP columns, on both.

| Group of columns | Baseline | GFP | Baseline + GFP |
|---|---|---|---|
| amount | 1.58 | - | 1.21 |
| time of day and week | 0.66 | - | 0.40 |
| time since last transaction | 2.74 | - | 2.14 |
| payment format | 4.98 | - | 5.04 |
| bank risk | 1.00 | - | 0.45 |
| same bank, self-loop | 0.48 | - | 0.45 |
| account types | 0.12 | 0.22 | 0.09 |
| GFP pattern counts | - | 0.16 | 0.04 |
| GFP fan and degree | - | 3.21 | 1.94 |
| GFP time statistics | - | 3.09 | 1.33 |
| GFP amount statistics | - | 3.23 | 1.06 |
| All baseline columns and account types | 11.56 | 0.22 | 9.77 |
| All GFP columns | - | 9.69 | 4.38 |

The ten columns with the largest values in the model on both column sets:

| Column | Mean absolute SHAP value |
|---|---|
| `PayFmt_ACH` | 4.71 |
| `Dt_Src_Log` | 1.51 |
| `Amount_Log` | 1.21 |
| `source_ratio_out` (GFP) | 0.92 |
| `Dt_Dst_Log` | 0.63 |
| `dest_ratio_in` (GFP) | 0.48 |
| `Is_Self_Loop` | 0.42 |
| `source_avg_ts_in` (GFP) | 0.31 |
| `Src_Bank_Risk` | 0.24 |
| `source_avg_amt_in` (GFP) | 0.24 |

- The payment format is the largest group in both models that have it, and nearly all of it is one column, `PayFmt_ACH`.
- With both column sets, the baseline columns hold about twice the total of the GFP columns.
- The GFP pattern counts (the columns that count cycles and scatter-gather patterns) are the smallest GFP group in both
  models that have them. Per typology the picture is the same (notebook, A3).

**GNNs: which neighbour transactions matter.** GNNExplainer gives every neighbour transaction of an explained transaction a
weight. Neighbours one step away, by kind: of the same attempt, laundering of other attempts, licit. `beats`: how often a
neighbour of the first kind has a higher weight than one of the second kind around the same explained transaction (the
ROC-AUC of the weights, per explained transaction, then averaged; 50 = no difference); in brackets the explained
transactions that have both kinds.

| Run | Mean weight: same attempt | other laundering | licit | Same attempt beats licit (%) | Other laundering beats licit (%) | Same attempt beats other laundering (%) |
|---|---|---|---|---|---|---|
| PNA c2, inductive | 0.43 | 0.42 | 0.37 | 64 (427) | 72 (85) | 40 (53) |
| PNA c4, inductive | 0.37 | 0.40 | 0.34 | 63 (427) | 67 (85) | 49 (53) |
| GIN c2, inductive | 0.45 | 0.56 | 0.44 | 59 (427) | 68 (85) | 42 (53) |
| GIN c4, inductive | 0.40 | 0.41 | 0.36 | 60 (427) | 61 (85) | 56 (53) |
| PNA c2, inductive + later days | 0.42 | 0.43 | 0.36 | 63 (450) | 70 (87) | 46 (64) |
| PNA c4, inductive + later days | 0.35 | 0.40 | 0.33 | 60 (450) | 67 (87) | 47 (64) |
| GIN c2, inductive + later days | 0.45 | 0.54 | 0.42 | 62 (450) | 70 (87) | 50 (64) |
| GIN c4, inductive + later days | 0.39 | 0.39 | 0.35 | 59 (450) | 61 (87) | 55 (64) |
| PNA c2, transductive + later days | 0.43 | 0.43 | 0.37 | 63 (450) | 71 (87) | 40 (64) |
| PNA c4, transductive + later days | 0.37 | 0.37 | 0.34 | 61 (450) | 67 (87) | 49 (64) |
| GIN c2, transductive + later days | 0.47 | 0.59 | 0.41 | 59 (450) | 62 (87) | 45 (64) |
| GIN c4, transductive + later days | 0.38 | 0.41 | 0.35 | 56 (450) | 60 (87) | 58 (64) |

The other three splits have their own test sets, so their values are read inside one split only.

| Run | Mean weight: same attempt | other laundering | licit | Same attempt beats licit (%) | Other laundering beats licit (%) | Same attempt beats other laundering (%) |
|---|---|---|---|---|---|---|
| PNA c2, random transactions | 0.42 | 0.43 | 0.35 | 68 (311) | 70 (72) | 58 (55) |
| PNA c4, random transactions | 0.34 | 0.34 | 0.32 | 60 (311) | 62 (72) | 56 (55) |
| GIN c2, random transactions | 0.43 | 0.53 | 0.38 | 64 (311) | 64 (72) | 59 (55) |
| GIN c4, random transactions | 0.37 | 0.39 | 0.33 | 60 (311) | 62 (72) | 54 (55) |
| PNA c2, random attempts | 0.42 | 0.40 | 0.36 | 65 (348) | 66 (74) | 61 (53) |
| PNA c4, random attempts | 0.37 | 0.37 | 0.33 | 63 (348) | 64 (74) | 59 (53) |
| GIN c2, random attempts | 0.45 | 0.55 | 0.40 | 64 (348) | 67 (74) | 56 (53) |
| GIN c4, random attempts | 0.37 | 0.38 | 0.33 | 60 (348) | 66 (74) | 58 (53) |
| PNA c2, communities | 0.40 | 0.40 | 0.35 | 66 (243) | 73 (9) | 61 (7) |
| PNA c4, communities | 0.34 | 0.37 | 0.32 | 60 (243) | 73 (9) | 60 (7) |
| GIN c2, communities | 0.42 | 0.40 | 0.38 | 64 (243) | 74 (9) | 62 (7) |
| GIN c4, communities | 0.34 | 0.38 | 0.33 | 59 (243) | 69 (9) | 50 (7) |

- In all 24 runs a laundering neighbour, of the same attempt or of another one, has a higher mean weight than a licit
  one, and beats it more often than not (56 to 74%). The difference in mean weight is small (0.01 to 0.18).
- In the time split, a neighbour of the same attempt does not beat laundering of other attempts (40 to 58%). In the
  other three splits it does a little more often than not (50 to 62%); the community split has only 7 explained
  transactions with both kinds.

**First, middle and last transaction of an attempt** (time split, c2). First and last are those of the whole attempt.
Scores in log-odds.

| Run | Place | Transactions | Mean score | Neighbours of its attempt | Of them earlier | Their mean weight |
|---|---|---|---|---|---|---|
| PNA, inductive | first | 73 | 3.19 | 0.85 | 0.00 | 0.52 |
| | middle | 528 | 3.78 | 4.40 | 3.55 | 0.46 |
| | last | 68 | 3.36 | 4.18 | 4.18 | 0.44 |
| GIN, inductive | first | 73 | 0.46 | 0.85 | 0.00 | 0.51 |
| | middle | 528 | 0.79 | 4.40 | 3.55 | 0.48 |
| | last | 68 | 1.37 | 4.18 | 4.18 | 0.50 |
| PNA, inductive + later days | first | 73 | 3.82 | 3.19 | 0.00 | 0.45 |
| | middle | 528 | 4.05 | 5.69 | 3.74 | 0.44 |
| | last | 68 | 3.35 | 4.21 | 4.21 | 0.45 |
| GIN, inductive + later days | first | 73 | 2.53 | 3.19 | 0.00 | 0.49 |
| | middle | 528 | 1.78 | 5.69 | 3.74 | 0.46 |
| | last | 68 | 1.62 | 4.21 | 4.21 | 0.50 |
| PNA, transductive + later days | first | 73 | 3.91 | 3.19 | 0.00 | 0.46 |
| | middle | 528 | 3.85 | 5.69 | 3.74 | 0.44 |
| | last | 68 | 3.34 | 4.21 | 4.21 | 0.45 |
| GIN, transductive + later days | first | 73 | 2.80 | 3.19 | 0.00 | 0.49 |
| | middle | 528 | 2.89 | 5.69 | 3.74 | 0.46 |
| | last | 68 | 2.70 | 4.21 | 4.21 | 0.46 |

- Without the later days a first transaction has on average fewer than one neighbour of its attempt; with them it has
  about three, and its mean score is higher in both models.

**Not answered here:** which columns a GNN uses. The earlier version of this section (our own group Shapley values and
the attempt-changed test) is in the git history of this file; its runs are in `outputs/explanations_group_shapley/`.

## 17. LightGBM on the four splits

`outputs/train/lightgbm/lightgbm_readout-full[_split-<split>]/`, run in `notebooks/lightgbm_splits_runs.ipynb`.
LightGBM on the 93 input columns, on the splits of sections 11, 12, 13 and 15. It scores the same transactions as the
GNNs of those sections. The eight values of the search winner of section 1 are used; nothing is searched again. The
model is fitted on the train rows only, up to 1,000 trees. The number of trees (best validation PR-AUC, checked every
25 trees) and the threshold come from validation. Five seeds (42–46), mean ± standard deviation; the seed changes the
model, not the split.

| Split | PR-AUC | F1 | Precision | Recall | Trees |
|---|---|---|---|---|---|
| Temporal | 47.7 ± 0.7 | 51.5 ± 1.0 | 64.5 ± 3.4 | 42.9 ± 0.9 | 975 to 1,000 |
| Random transactions | 51.7 ± 0.2 | 57.0 ± 0.3 | 78.1 ± 2.7 | 45.0 ± 1.2 | 950 to 1,000 |
| Random attempts | 51.4 ± 0.2 | 56.2 ± 0.3 | 74.6 ± 2.0 | 45.1 ± 1.0 | 950 to 1,000 |
| Communities | 44.1 ± 0.2 | 50.5 ± 0.3 | 69.8 ± 2.7 | 39.6 ± 1.0 | 850 to 1,000 |

Test PR-AUC against PNA on the same columns (seed 42; sections 11, 12, 13 and 15):

| Split | LightGBM | PNA c3 (no message passing) | PNA c4 (message passing) |
|---|---|---|---|
| Temporal | 47.7 | 43.2 | 58.0 |
| Random transactions | 51.7 | 48.4 | 60.1 |
| Random attempts | 51.4 | 48.9 | 60.8 |
| Communities | 44.1 | 45.2 | 54.1 |

- Not like for like with section 1: there LightGBM was refitted on train + validation, here on train only. The
  temporal row is the reference for the three other rows.
- The split moves LightGBM as it moves the GNNs: against the temporal split, test PR-AUC is 4.0 points higher with the
  random split of the transactions, 3.7 higher with the random split of the attempts and 3.6 lower with the community
  split. The test sets differ and hold different shares of laundering (0.113%, 0.089%, 0.093%, 0.071%), which also
  moves PR-AUC.
- Without message passing, LightGBM and PNA are close: LightGBM is 4.5, 3.3 and 2.4 points above PNA c3 on the first
  three splits and 1.1 below on the community split. PNA has one seed, with a noise of about 2 points.
- With message passing, PNA c4 is 8.4 to 10.3 points above LightGBM on every split. The gain of the graph does not
  depend on the split.
- 15 of the 20 runs keep all 1,000 trees, the cap, so more trees might score a little higher.
- On the community split the train score is far above validation and test (section 14), as for the GNNs of section 15.

## 18. Five seeds: the GNN grids, control runs, batch normalisation

`outputs/five_seeds/train/<model>/<run>/seed-<42..46>/`, `outputs/five_seeds/batch_norm/`. The six grids of sections 2,
9, 11, 12, 13 and 15 trained again with seeds 42 to 46: 840 runs, 819 on Leonardo and 21 on Kaggle (inductive: PNA c1
seeds 42 and 46, c2, c3, c4 all seeds, c5 seeds 42 and 43; transductive: Transformer c5 seeds 42 and 43). All with the
default settings (4 sampling processes, mixed precision). Mean ± standard deviation over the seeds. The seed changes
the model, not the split, so the deviation does not cover the choice of the split. In a difference, "(4/5)" means that
it is above zero in four of the five seeds, compared seed by seed.

### Test PR-AUC

Inductive (as section 2):

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 33.5 ± 1.0 | 33.7 ± 0.4 | 33.6 ± 0.3 | 38.5 ± 1.1 |
| c2 | base | base | 42.9 ± 2.0 | 38.7 ± 0.8 | 53.5 ± 0.6 | 56.9 ± 0.7 |
| c3 | none | base + GFP | 42.9 ± 0.6 | 41.6 ± 0.5 | 41.1 ± 0.2 | 44.2 ± 1.6 |
| c4 | base + GFP | base + GFP | 48.0 ± 1.5 | 45.3 ± 0.4 | 57.8 ± 0.6 | 56.9 ± 1.3 |
| c5 | base | base + GFP | 47.2 ± 1.7 | 45.2 ± 0.6 | 55.7 ± 0.5 | 57.7 ± 1.0 |
| c6 | base | GFP | 40.2 ± 1.4 | 31.3 ± 0.8 | 50.6 ± 0.9 | 54.4 ± 0.5 |
| c7 | none | GFP | 19.7 ± 1.2 | 12.4 ± 0.9 | 13.3 ± 0.6 | 30.2 ± 0.3 |

Transductive (as section 9):

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 39.4 ± 0.4 | 34.1 ± 0.3 | 34.0 ± 0.3 | 39.4 ± 1.9 |
| c2 | base | base | 47.5 ± 1.0 | 40.2 ± 0.4 | 53.6 ± 1.0 | 56.3 ± 0.8 |
| c3 | none | base + GFP | 45.6 ± 0.4 | 41.7 ± 0.6 | 41.2 ± 0.2 | 44.9 ± 0.2 |
| c4 | base + GFP | base + GFP | 51.7 ± 1.3 | 46.5 ± 0.3 | 56.0 ± 0.6 | 56.7 ± 0.8 |
| c5 | base | base + GFP | 51.5 ± 0.7 | 45.7 ± 0.4 | 56.4 ± 0.5 | 57.4 ± 1.0 |
| c6 | base | GFP | 44.3 ± 0.7 | 32.8 ± 0.3 | 51.4 ± 0.3 | 54.5 ± 0.7 |
| c7 | none | GFP | 24.6 ± 0.4 | 13.3 ± 0.6 | 13.7 ± 0.6 | 29.1 ± 0.4 |

Transductive with the later days (as section 11):

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 39.4 ± 0.5 | 34.6 ± 0.4 | 34.7 ± 0.3 | 40.4 ± 1.5 |
| c2 | base | base | 50.9 ± 1.0 | 41.1 ± 0.8 | 55.6 ± 1.1 | 57.4 ± 0.5 |
| c3 | none | base + GFP | 45.4 ± 0.2 | 41.8 ± 0.4 | 41.3 ± 0.3 | 45.8 ± 1.5 |
| c4 | base + GFP | base + GFP | 53.7 ± 0.9 | 47.1 ± 0.2 | 56.8 ± 0.8 | 58.0 ± 0.4 |
| c5 | base | base + GFP | 53.7 ± 0.9 | 46.1 ± 0.6 | 57.9 ± 0.3 | 59.0 ± 0.4 |
| c6 | base | GFP | 47.1 ± 0.8 | 34.2 ± 0.3 | 52.4 ± 0.7 | 56.0 ± 0.5 |
| c7 | none | GFP | 24.5 ± 0.5 | 13.6 ± 0.9 | 14.7 ± 0.5 | 30.2 ± 1.1 |

Random split of the transactions (as section 12):

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 41.2 ± 0.3 | 35.3 ± 0.4 | 34.6 ± 0.3 | 43.3 ± 0.7 |
| c2 | base | base | 54.2 ± 0.1 | 44.0 ± 0.3 | 56.0 ± 0.3 | 58.5 ± 0.5 |
| c3 | none | base + GFP | 48.2 ± 0.3 | 42.7 ± 0.6 | 42.5 ± 0.2 | 49.3 ± 0.8 |
| c4 | base + GFP | base + GFP | 56.9 ± 0.2 | 49.6 ± 0.4 | 57.7 ± 0.4 | 59.4 ± 0.3 |
| c5 | base | base + GFP | 55.8 ± 0.2 | 48.4 ± 0.5 | 56.8 ± 0.5 | 59.2 ± 0.1 |
| c6 | base | GFP | 48.3 ± 0.3 | 34.7 ± 0.6 | 51.4 ± 0.4 | 56.2 ± 0.6 |
| c7 | none | GFP | 25.5 ± 0.2 | 17.1 ± 0.9 | 18.0 ± 0.3 | 30.2 ± 0.3 |

Random split of the laundering attempts (as section 13):

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 40.7 ± 0.6 | 34.8 ± 0.5 | 33.8 ± 0.3 | 43.9 ± 1.5 |
| c2 | base | base | 54.5 ± 0.4 | 43.3 ± 0.4 | 57.2 ± 0.7 | 60.2 ± 0.4 |
| c3 | none | base + GFP | 48.5 ± 0.2 | 43.9 ± 0.7 | 43.7 ± 0.2 | 50.0 ± 1.2 |
| c4 | base + GFP | base + GFP | 56.4 ± 0.6 | 50.5 ± 0.6 | 59.9 ± 0.6 | 60.3 ± 0.5 |
| c5 | base | base + GFP | 56.4 ± 0.5 | 48.9 ± 0.6 | 58.5 ± 0.4 | 60.7 ± 0.5 |
| c6 | base | GFP | 51.1 ± 0.6 | 38.3 ± 0.9 | 54.1 ± 0.3 | 59.4 ± 0.3 |
| c7 | none | GFP | 26.7 ± 0.5 | 20.0 ± 0.8 | 21.0 ± 0.3 | 32.5 ± 0.9 |

Split by community (as section 15):

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 36.5 ± 0.6 | 33.0 ± 0.5 | 32.6 ± 0.5 | 40.4 ± 0.9 |
| c2 | base | base | 47.1 ± 0.3 | 39.5 ± 0.4 | 50.4 ± 0.8 | 54.1 ± 0.7 |
| c3 | none | base + GFP | 42.3 ± 0.5 | 38.1 ± 0.6 | 37.9 ± 0.4 | 45.2 ± 0.5 |
| c4 | base + GFP | base + GFP | 49.9 ± 0.6 | 43.3 ± 0.4 | 52.3 ± 0.3 | 54.1 ± 0.6 |
| c5 | base | base + GFP | 48.6 ± 0.3 | 42.6 ± 0.6 | 51.3 ± 0.2 | 55.1 ± 0.2 |
| c6 | base | GFP | 40.7 ± 0.7 | 28.5 ± 0.3 | 45.9 ± 0.8 | 53.0 ± 0.2 |
| c7 | none | GFP | 18.6 ± 0.3 | 10.1 ± 0.7 | 10.7 ± 0.7 | 25.4 ± 0.9 |

### What the GFP features add

c4 against c2 (GFP in message passing and at the classifier):

| Setting | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| Inductive | +5.1 (5/5) | +6.6 (5/5) | +4.3 (5/5) | +0.0 (3/5) |
| Transductive | +4.2 (5/5) | +6.3 (5/5) | +2.4 (5/5) | +0.4 (4/5) |
| + later days | +2.8 (5/5) | +5.9 (5/5) | +1.2 (4/5) | +0.6 (4/5) |
| Random transactions | +2.6 (5/5) | +5.7 (5/5) | +1.7 (5/5) | +1.0 (5/5) |
| Random attempts | +1.9 (5/5) | +7.2 (5/5) | +2.7 (5/5) | +0.0 (4/5) |
| Communities | +2.9 (5/5) | +3.8 (5/5) | +1.9 (5/5) | +0.0 (1/5) |

c5 against c2 (GFP at the classifier only):

| Setting | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| Inductive | +4.3 (5/5) | +6.4 (5/5) | +2.2 (5/5) | +0.8 (4/5) |
| Transductive | +4.0 (5/5) | +5.5 (5/5) | +2.8 (5/5) | +1.1 (4/5) |
| + later days | +2.8 (5/5) | +5.0 (5/5) | +2.2 (5/5) | +1.5 (5/5) |
| Random transactions | +1.6 (5/5) | +4.5 (5/5) | +0.8 (5/5) | +0.8 (5/5) |
| Random attempts | +1.8 (5/5) | +5.6 (5/5) | +1.3 (5/5) | +0.5 (3/5) |
| Communities | +1.5 (5/5) | +3.2 (5/5) | +0.9 (4/5) | +1.0 (5/5) |

c3 against c1 (GFP at the classifier, no edge features in message passing; messages are still passed along the edges):

| Setting | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| Inductive | +9.4 (5/5) | +7.9 (5/5) | +7.5 (5/5) | +5.6 (5/5) |
| Transductive | +6.2 (5/5) | +7.6 (5/5) | +7.2 (5/5) | +5.5 (5/5) |
| + later days | +6.0 (5/5) | +7.1 (5/5) | +6.6 (5/5) | +5.4 (5/5) |
| Random transactions | +7.0 (5/5) | +7.4 (5/5) | +7.9 (5/5) | +6.1 (5/5) |
| Random attempts | +7.8 (5/5) | +9.1 (5/5) | +9.9 (5/5) | +6.1 (5/5) |
| Communities | +5.7 (5/5) | +5.1 (5/5) | +5.3 (5/5) | +4.8 (5/5) |

- With message passing, GFP raises the mean of GIN, GATv2 and the Transformer in every setting, GATv2 most. PNA gains
  0.0 to 1.0 points on c4 and 0.5 to 1.5 on c5: little or nothing.
- When the messages carry no edge features (c1, c3), GFP at the classifier helps every operator, PNA too (4.8 to 6.1
  points). Once the messages carry the transaction features (c2, c4, c5), PNA gains little. This suggests that PNA can
  learn most of what GFP adds from the transaction features of the neighbours.
- c4 is not clearly the best configuration: in the inductive grid c4 and c5 are level for GIN and GATv2, and PNA scores
  highest on c5. Section 2 found c4 best for every operator with one seed.

### PNA against the Transformer

PNA minus Transformer, test PR-AUC:

| Setting | c2 | c4 | c5 |
|---|---|---|---|
| Inductive | +3.4 (5/5) | −0.9 (0/5) | +2.0 (5/5) |
| Transductive | +2.8 (5/5) | +0.7 (3/5) | +1.0 (4/5) |
| + later days | +1.8 (5/5) | +1.2 (4/5) | +1.1 (5/5) |
| Random transactions | +2.5 (5/5) | +1.7 (5/5) | +2.5 (5/5) |
| Random attempts | +3.0 (5/5) | +0.4 (4/5) | +2.2 (5/5) |
| Communities | +3.7 (5/5) | +1.8 (5/5) | +3.8 (5/5) |

- Without GFP (c2) PNA is ahead in every setting and every seed. With GFP on c4 the lead shrinks everywhere, and in the
  inductive grid the Transformer is slightly ahead. The best inductive scores of the two are level (PNA c5, Transformer c4).
- Over the 42 cells of the six tables, PNA has the highest mean in 39. The exceptions: the Transformer on c4 in the
  inductive grid, and in the transductive grid GIN on c3 (0.7 higher) and on c1 (level with PNA).

### The settings

Mean change over c1 to c7, test PR-AUC. The first two rows score the same test transactions; the others have other test
sets with other shares of laundering, so they are not like for like (sections 12, 13, 15).

| Change | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| Transductive against inductive | +4.3 | +0.9 | +0.1 | −0.1 |
| + later days against transductive | +1.4 | +0.6 | +1.0 | +1.2 |
| Random transactions against later days | +2.2 | +1.9 | +0.5 | +1.3 |
| Random attempts against later days | +2.8 | +3.0 | +2.1 | +2.9 |
| Communities against later days | −4.4 | −3.4 | −4.6 | −2.8 |

- The transductive setting helps GIN only. The one-seed drop of PNA in section 9 is not confirmed.
- The later days add about 1 point for every operator.
- The community split lowers every operator, as in section 15. Its train PR-AUC is 9 to 13 points above the test one.

### Control runs

Transductive, c2 (`random_rewiring`, `edge_feature_noise`, `node_feature_noise`; README, "Random rewiring and feature
noise"). Test PR-AUC, change against the normal run in brackets:

| Run | PNA | GIN |
|---|---|---|
| Normal | 56.3 ± 0.8 | 47.5 ± 1.0 |
| Random rewiring | 47.3 ± 1.0 (−9.0) | 42.7 ± 0.7 (−4.8) |
| Edge feature noise | 8.0 ± 1.0 (−48.3) | 4.1 ± 0.4 (−43.4) |
| Account feature noise | 54.2 ± 1.0 (−2.1) | 44.2 ± 1.2 (−3.4) |

- The transaction features carry most of the signal. The real connections add to it, more for PNA than for GIN.
- The account types matter little, but the small drop appears in every seed of both operators.
- Without the transaction features the scores stay far above the laundering share of the test set (0.113%).

### Batch normalisation

`hyperparameters.norm=batch` (after each message-passing layer), inductive. GIN already has one batch normalisation
inside its MLP, so these GIN runs have two. Test PR-AUC:

| Operator | Config | Without | With | Change |
|---|---|---|---|---|
| GIN | c2 | 42.9 ± 2.0 | 42.3 ± 1.3 | −0.6 (2/5) |
| GIN | c4 | 48.0 ± 1.5 | 48.0 ± 1.5 | +0.0 (2/5) |
| GATv2 | c2 | 38.7 ± 0.8 | 40.2 ± 1.2 | +1.5 (4/5) |
| GATv2 | c4 | 45.3 ± 0.4 | 46.0 ± 0.5 | +0.6 (5/5) |
| Transformer | c2 | 53.5 ± 0.6 | 54.9 ± 0.6 | +1.4 (5/5) |
| Transformer | c4 | 57.8 ± 0.6 | 56.8 ± 0.7 | −1.1 (1/5) |
| PNA | c2 | 56.9 ± 0.7 | 54.7 ± 0.7 | −2.2 (0/5) |
| PNA | c4 | 56.9 ± 1.3 | 56.5 ± 0.5 | −0.4 (1/5) |

- No common direction: GATv2 gains 0.6 to 1.5 points, PNA loses 2.2 on c2, GIN does not change, the Transformer gains on
  c2 and loses on c4. The fixed architecture has none.

### Later days in the test graph

`outputs/five_seeds/rescore/<model>/<run>/seed-<42..46>/`. The trained inductive models score the test set again with
the later days as neighbours, as in section 10: 140 runs, 121 on Leonardo and 19 on Kaggle (the PNA models trained on
Kaggle). Scored without the later days, every model repeats its saved test PR-AUC within 0.1 points. Test PR-AUC with
the later days; in brackets the mean change against without, and in how many seeds it is above zero:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 34.1 ± 1.2 (+0.6, 5/5) | 34.2 ± 0.4 (+0.5, 5/5) | 34.3 ± 0.4 (+0.6, 5/5) | 40.8 ± 1.1 (+2.2, 5/5) |
| c2 | base | base | 47.0 ± 1.4 (+4.1, 5/5) | 39.6 ± 0.9 (+0.9, 5/5) | 55.5 ± 0.5 (+2.0, 5/5) | 58.3 ± 0.9 (+1.5, 5/5) |
| c3 | none | base + GFP | 42.5 ± 0.6 (−0.4, 0/5) | 41.7 ± 0.5 (+0.1, 5/5) | 41.3 ± 0.2 (+0.2, 5/5) | 44.6 ± 2.1 (+0.4, 4/5) |
| c4 | base + GFP | base + GFP | 50.5 ± 1.7 (+2.5, 5/5) | 45.6 ± 0.3 (+0.3, 5/5) | 58.8 ± 0.6 (+1.0, 5/5) | 57.9 ± 1.1 (+1.0, 5/5) |
| c5 | base | base + GFP | 50.0 ± 1.3 (+2.8, 5/5) | 45.5 ± 0.7 (+0.3, 5/5) | 57.2 ± 0.5 (+1.5, 5/5) | 58.9 ± 0.9 (+1.2, 5/5) |
| c6 | base | GFP | 43.0 ± 1.2 (+2.9, 5/5) | 32.3 ± 0.8 (+1.0, 5/5) | 51.1 ± 0.8 (+0.5, 5/5) | 55.3 ± 0.5 (+1.0, 5/5) |
| c7 | none | GFP | 20.3 ± 1.1 (+0.7, 5/5) | 12.7 ± 0.9 (+0.3, 5/5) | 13.8 ± 0.6 (+0.5, 5/5) | 32.8 ± 0.4 (+2.6, 5/5) |

- The later days raise the mean in 27 of 28 cells, as in section 10. Mean change over c1 to c7: GIN +1.9, GATv2 +0.5,
  Transformer +0.9, PNA +1.4. GIN c3 falls a little in every seed.
- GIN gains most when the messages carry the transaction features (c2, c4, c5, c6: +2.5 to +4.1), PNA when they carry
  none (c1, c7).

### First and last transaction of a laundering attempt

`D:/gnn_for_aml_outputs/first_last_five_seeds_exact/` (Kaggle `first-last-five-seeds`). The trained c2 models score
validation and test again. Attempts of two or more transactions, ordered by time over the whole attempt. The PR-AUC of a
group compares its transactions with all licit transactions of the same sets; the other laundering transactions are left
out. Each cell: first / last transaction.

Validation and test together. "Inductive, later days at test" = the inductive models; only the test graph gets the later days,
validation is scored on its own graph and never sees the test period:

| Setting | GIN | GATv2 | Transformer | PNA | Transactions |
|---|---|---|---|---|---|
| Inductive | 24.2 ± 1.0 / 42.1 ± 1.1 | 25.1 ± 1.2 / 30.0 ± 1.5 | 37.8 ± 2.3 / 55.8 ± 1.3 | 51.2 ± 3.6 / 61.9 ± 3.0 | 142 / 135 |
| Inductive, later days at test | 34.2 ± 1.4 / 42.4 ± 1.3 | 29.2 ± 1.3 / 29.9 ± 1.4 | 46.3 ± 2.1 / 55.3 ± 1.3 | 56.1 ± 3.4 / 61.3 ± 3.0 | 142 / 135 |
| Transductive | 30.8 ± 2.5 / 46.6 ± 3.0 | 26.5 ± 1.4 / 31.3 ± 1.5 | 41.8 ± 4.9 / 56.1 ± 5.5 | 51.7 ± 3.8 / 59.5 ± 2.3 | 142 / 135 |
| + later days | 40.2 ± 1.7 / 45.9 ± 2.0 | 29.9 ± 1.2 / 32.2 ± 1.6 | 50.9 ± 2.7 / 53.7 ± 4.0 | 57.1 ± 2.9 / 58.6 ± 1.8 | 142 / 135 |
| Random transactions | 49.4 ± 1.4 / 44.8 ± 1.7 | 28.4 ± 1.3 / 24.3 ± 1.2 | 56.6 ± 4.3 / 49.6 ± 4.2 | 67.5 ± 1.9 / 65.1 ± 1.4 | 120 / 90 |
| Random attempts | 44.2 ± 2.9 / 46.5 ± 3.6 | 29.0 ± 0.7 / 21.8 ± 0.9 | 54.1 ± 5.2 / 55.0 ± 6.7 | 63.4 ± 2.1 / 69.3 ± 2.8 | 135 / 89 |
| Communities | 33.9 ± 0.5 / 34.3 ± 1.5 | 37.8 ± 1.1 / 29.4 ± 2.7 | 47.3 ± 4.3 / 53.8 ± 4.1 | 58.3 ± 2.7 / 63.3 ± 2.8 | 97 / 60 |

Test only:

| Setting | GIN | GATv2 | Transformer | PNA | Transactions |
|---|---|---|---|---|---|
| Inductive | 21.8 ± 2.3 / 37.2 ± 2.1 | 26.8 ± 1.6 / 24.8 ± 1.4 | 46.0 ± 2.7 / 53.0 ± 2.6 | 50.7 ± 3.0 / 55.2 ± 3.0 | 73 / 68 |
| Transductive | 31.2 ± 1.9 / 43.9 ± 3.1 | 26.5 ± 1.1 / 25.7 ± 1.6 | 46.7 ± 5.4 / 53.3 ± 6.2 | 51.7 ± 3.8 / 53.4 ± 1.3 | 73 / 68 |
| + later days | 45.4 ± 1.4 / 42.1 ± 1.4 | 33.1 ± 1.2 / 26.9 ± 1.3 | 59.7 ± 3.7 / 48.9 ± 3.8 | 60.4 ± 3.2 / 51.7 ± 1.1 | 73 / 68 |
| Random transactions | 57.6 ± 1.4 / 51.3 ± 1.7 | 33.5 ± 1.2 / 34.4 ± 0.3 | 62.0 ± 4.2 / 48.0 ± 4.4 | 69.9 ± 1.9 / 66.5 ± 1.2 | 74 / 42 |
| Random attempts | 42.0 ± 2.0 / 47.9 ± 2.3 | 27.3 ± 1.0 / 23.8 ± 2.9 | 49.3 ± 6.2 / 52.9 ± 8.6 | 61.2 ± 3.6 / 71.2 ± 4.8 | 71 / 44 |
| Communities | 32.9 ± 0.7 / 43.2 ± 1.2 | 36.1 ± 2.3 / 47.6 ± 5.0 | 45.8 ± 1.8 / 61.2 ± 2.9 | 56.3 ± 2.7 / 71.9 ± 3.1 | 42 / 27 |
| Inductive, later days at test | 40.1 ± 2.7 / 38.1 ± 2.1 | 33.7 ± 2.2 / 24.7 ± 1.4 | 60.2 ± 2.0 / 51.8 ± 2.5 | 60.1 ± 3.2 / 54.3 ± 2.7 | 73 / 68 |

- Inductive and transductive, validation and test together: the last transaction scores higher than the first for every
  operator in every seed. On the test set alone this does not hold for GATv2, and in the transductive setting it is not
  clear for PNA.
- The later days raise the first transaction for every operator. On validation and test together the
  difference becomes smaller, and the last one stays ahead on average. On the test set alone the first one is ahead for
  every operator, in the transductive setting in every seed.
- The three splits have other transactions in their sets, so they are not like for like with the rows above them.
- Validation chose the best epoch and the threshold, so its scores can be slightly high. The deviation covers the seed
  only, not the small number of transactions.

**Same attempts only.** 88 of the 135 last transactions belong to attempts that started in the train period. 47 attempts
(2 to 22 transactions, median 4) have their first and their last transaction in validation or test. Each cell: first /
last transaction of these 47. PR-AUC:

| Setting | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| Inductive | 14.4 ± 1.2 / 18.2 ± 1.0 | 9.9 ± 1.8 / 17.7 ± 1.6 | 19.7 ± 2.7 / 28.8 ± 1.6 | 33.7 ± 5.4 / 40.4 ± 4.4 |
| Inductive, later days at test | 14.7 ± 1.2 / 19.8 ± 1.0 | 9.8 ± 1.8 / 17.7 ± 1.6 | 19.1 ± 2.6 / 28.5 ± 1.8 | 32.7 ± 5.3 / 39.9 ± 4.4 |
| Transductive | 17.4 ± 3.0 / 22.2 ± 3.9 | 9.2 ± 1.3 / 17.0 ± 0.3 | 22.1 ± 3.9 / 31.3 ± 6.1 | 30.9 ± 1.9 / 37.5 ± 2.7 |
| + later days | 17.9 ± 0.9 / 23.3 ± 2.1 | 9.2 ± 1.4 / 18.4 ± 1.1 | 21.4 ± 1.9 / 30.3 ± 2.9 | 29.4 ± 2.0 / 38.0 ± 2.3 |

Mean model score (0 = licit, 100 = laundering; each model has its own scale):

| Setting | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| Inductive | 64.9 ± 2.8 / 72.3 ± 3.6 | 40.0 ± 1.0 / 44.9 ± 1.2 | 66.2 ± 3.1 / 75.8 ± 2.1 | 76.3 ± 2.0 / 87.0 ± 2.5 |
| Inductive, later days at test | 65.9 ± 2.6 / 74.5 ± 3.2 | 40.0 ± 1.0 / 45.1 ± 1.3 | 66.3 ± 3.1 / 76.8 ± 1.8 | 76.1 ± 1.9 / 86.8 ± 2.4 |
| Transductive | 67.2 ± 2.4 / 75.2 ± 2.9 | 41.4 ± 2.4 / 46.4 ± 1.7 | 68.2 ± 2.5 / 78.0 ± 3.0 | 75.8 ± 2.0 / 83.6 ± 3.2 |
| + later days | 70.3 ± 2.9 / 78.9 ± 1.5 | 41.5 ± 3.4 / 48.4 ± 3.3 | 71.1 ± 1.6 / 80.6 ± 2.0 | 75.1 ± 1.8 / 82.7 ± 2.3 |

- The last transaction has the higher PR-AUC and the higher mean score for every operator, in every setting and every seed.
- The evidence is weak: within an attempt the last transaction scores higher in 22 to 29 of the 47, and when the attempts
  are resampled the difference of the mean scores can reach zero in almost every cell.
- The later days change little here, because these attempts end before the cutoff.

**What a transaction sees of its attempt.** Messages go from sender to receiver only, so an account gets information from
its incoming transactions; a payment that leaves the receiver afterwards is not seen, even when it is in the graph. Share
of the first / last transactions (142 / 135) with at least one other transaction of their attempt within the two layers:

| Setting | First | Last |
|---|---|---|
| Inductive | 24% | 80% |
| Inductive, later days at test | 37% | 80% |
| Transductive | 35% | 80% |
| + later days | 51% | 80% |

- The PR-AUC of the first transaction rises with this share, that of the last one changes less. This is a likely
  reason for the difference, not a proof. A run with messages in both directions (`reverse_mp`) would test it.

### Recall@1%, c2

The share of the test laundering transactions that are among the 1% of test transactions with the highest scores. The
training runs did not save it, so the trained c2 models scored the test set again (Kaggle; the score of every
transaction is in `D:/gnn_for_aml_outputs/five_seeds_c2_predictions/scores.zip`, per-seed values and script next to it).
Same rule as `test_recall_at_5pct` in `pipeline/metrics.py`, with 1% in place of 5%. Only c2; for c4 it exists with
seed 42 only. Mean ± standard deviation over the five seeds:

| Setting | GIN | GATv2 | Transformer | PNA | Laundering in test |
|---|---|---|---|---|---|
| Inductive | 71.2 ± 2.4 | 67.3 ± 0.5 | 79.3 ± 0.6 | 80.3 ± 0.8 | 1,143 |
| Inductive, later days at test | 72.7 ± 2.0 | 67.3 ± 0.5 | 80.0 ± 0.3 | 80.8 ± 0.7 | 1,143 |
| Transductive | 76.4 ± 1.4 | 68.4 ± 0.7 | 80.1 ± 0.2 | 81.2 ± 1.3 | 1,143 |
| + later days | 77.2 ± 1.6 | 68.1 ± 0.9 | 80.8 ± 0.3 | 81.7 ± 0.4 | 1,143 |
| Random transactions | 77.9 ± 0.5 | 69.1 ± 0.7 | 79.1 ± 0.5 | 80.8 ± 0.3 | 905 |
| Random attempts | 79.0 ± 0.5 | 70.5 ± 0.7 | 80.8 ± 0.3 | 82.1 ± 0.5 | 948 |
| Communities | 74.9 ± 1.0 | 67.6 ± 1.2 | 78.4 ± 0.6 | 80.6 ± 0.7 | 778 |

- The order of the operators is the same in every setting: PNA, Transformer, GIN, GATv2.
- The first four settings score the same test transactions, the last three each have their own.
- Check: Recall@5% computed from the same scores agrees with the saved `recall_at_5pct` of the 140 runs (largest
  difference 0.5 points, 0.02 on average; the scoring run repeats the training run only up to small differences).
- Some runs have 14 to 29 transactions with exactly the same score at the 1% cut. How such ties are ordered moves a
  single run by at most 0.3 points.

### F1, precision and recall

The threshold is chosen on validation, per run.

Inductive (as section 2):

| Config | Operator | F1 | Precision | Recall |
|---|---|---|---|---|
| c1 | GIN | 38.1 ± 1.1 | 47.4 ± 6.8 | 32.4 ± 2.6 |
| c1 | GATv2 | 40.2 ± 0.8 | 55.1 ± 3.1 | 31.7 ± 1.4 |
| c1 | Transformer | 39.4 ± 0.8 | 55.3 ± 6.9 | 31.0 ± 2.0 |
| c1 | PNA | 43.2 ± 1.7 | 52.0 ± 6.4 | 37.2 ± 1.1 |
| c2 | GIN | 47.9 ± 1.9 | 66.8 ± 4.4 | 37.6 ± 2.8 |
| c2 | GATv2 | 42.0 ± 0.9 | 53.1 ± 4.3 | 34.8 ± 1.2 |
| c2 | Transformer | 57.9 ± 0.7 | 80.5 ± 0.6 | 45.2 ± 0.7 |
| c2 | PNA | 60.9 ± 0.6 | 79.1 ± 3.2 | 49.6 ± 0.6 |
| c3 | GIN | 46.6 ± 0.5 | 61.5 ± 4.0 | 37.6 ± 1.2 |
| c3 | GATv2 | 46.4 ± 0.8 | 57.9 ± 5.0 | 38.8 ± 1.3 |
| c3 | Transformer | 45.4 ± 0.7 | 56.6 ± 3.8 | 38.0 ± 0.9 |
| c3 | PNA | 47.5 ± 1.8 | 59.6 ± 3.6 | 39.5 ± 1.1 |
| c4 | GIN | 52.2 ± 1.3 | 79.8 ± 4.1 | 38.8 ± 1.6 |
| c4 | GATv2 | 49.2 ± 0.6 | 64.3 ± 3.3 | 40.0 ± 1.3 |
| c4 | Transformer | 60.7 ± 1.0 | 80.0 ± 3.6 | 49.0 ± 1.1 |
| c4 | PNA | 60.3 ± 1.2 | 80.2 ± 6.7 | 48.6 ± 2.6 |
| c5 | GIN | 51.4 ± 2.4 | 70.4 ± 8.0 | 40.7 ± 1.1 |
| c5 | GATv2 | 49.6 ± 0.6 | 65.7 ± 6.1 | 40.1 ± 2.0 |
| c5 | Transformer | 59.2 ± 0.9 | 75.4 ± 4.2 | 48.8 ± 0.6 |
| c5 | PNA | 61.2 ± 0.3 | 78.5 ± 3.8 | 50.3 ± 1.6 |
| c6 | GIN | 45.1 ± 0.9 | 54.7 ± 1.9 | 38.4 ± 1.3 |
| c6 | GATv2 | 38.5 ± 0.8 | 43.3 ± 2.9 | 34.8 ± 1.3 |
| c6 | Transformer | 53.9 ± 0.8 | 67.2 ± 4.2 | 45.1 ± 2.0 |
| c6 | PNA | 57.6 ± 0.5 | 73.1 ± 2.3 | 47.6 ± 0.9 |
| c7 | GIN | 25.7 ± 1.0 | 26.5 ± 2.3 | 25.0 ± 0.8 |
| c7 | GATv2 | 19.9 ± 1.7 | 18.1 ± 3.2 | 22.4 ± 1.2 |
| c7 | Transformer | 21.1 ± 0.6 | 20.7 ± 1.4 | 21.7 ± 1.8 |
| c7 | PNA | 34.8 ± 0.7 | 36.6 ± 2.0 | 33.3 ± 1.1 |

Transductive (as section 9):

| Config | Operator | F1 | Precision | Recall |
|---|---|---|---|---|
| c1 | GIN | 44.4 ± 0.6 | 58.9 ± 5.0 | 35.7 ± 1.1 |
| c1 | GATv2 | 40.4 ± 0.5 | 53.7 ± 4.6 | 32.6 ± 1.5 |
| c1 | Transformer | 39.8 ± 0.5 | 53.8 ± 4.7 | 31.7 ± 1.2 |
| c1 | PNA | 43.2 ± 1.8 | 52.7 ± 5.6 | 36.9 ± 2.5 |
| c2 | GIN | 52.4 ± 1.0 | 76.1 ± 4.6 | 40.1 ± 1.1 |
| c2 | GATv2 | 43.2 ± 0.5 | 52.4 ± 4.7 | 37.0 ± 1.8 |
| c2 | Transformer | 57.4 ± 0.8 | 80.5 ± 2.8 | 44.7 ± 1.3 |
| c2 | PNA | 60.5 ± 0.6 | 83.1 ± 4.1 | 47.6 ± 1.0 |
| c3 | GIN | 48.6 ± 0.7 | 61.4 ± 3.5 | 40.3 ± 0.7 |
| c3 | GATv2 | 46.3 ± 0.9 | 56.8 ± 4.4 | 39.2 ± 1.4 |
| c3 | Transformer | 45.7 ± 0.4 | 56.6 ± 2.0 | 38.3 ± 0.8 |
| c3 | PNA | 47.0 ± 0.6 | 57.3 ± 4.0 | 39.9 ± 1.2 |
| c4 | GIN | 54.1 ± 1.6 | 70.6 ± 4.8 | 43.9 ± 1.1 |
| c4 | GATv2 | 50.5 ± 1.1 | 68.7 ± 6.2 | 40.0 ± 0.8 |
| c4 | Transformer | 59.1 ± 0.5 | 78.4 ± 4.7 | 47.6 ± 1.6 |
| c4 | PNA | 60.2 ± 1.3 | 78.8 ± 3.4 | 48.7 ± 0.4 |
| c5 | GIN | 55.4 ± 0.9 | 77.8 ± 3.4 | 43.1 ± 1.4 |
| c5 | GATv2 | 49.8 ± 0.4 | 66.5 ± 2.0 | 39.8 ± 1.0 |
| c5 | Transformer | 59.3 ± 0.9 | 76.7 ± 4.8 | 48.4 ± 1.0 |
| c5 | PNA | 60.9 ± 1.1 | 80.6 ± 3.7 | 48.9 ± 0.4 |
| c6 | GIN | 48.1 ± 0.8 | 58.0 ± 2.6 | 41.1 ± 1.1 |
| c6 | GATv2 | 39.0 ± 0.5 | 42.5 ± 1.6 | 36.1 ± 0.5 |
| c6 | Transformer | 54.9 ± 0.7 | 69.8 ± 3.0 | 45.2 ± 0.5 |
| c6 | PNA | 56.4 ± 0.9 | 70.3 ± 4.6 | 47.3 ± 1.1 |
| c7 | GIN | 28.4 ± 1.4 | 27.2 ± 3.9 | 30.2 ± 1.7 |
| c7 | GATv2 | 21.1 ± 1.2 | 20.3 ± 2.8 | 22.3 ± 1.2 |
| c7 | Transformer | 20.9 ± 0.8 | 18.9 ± 1.7 | 23.4 ± 1.0 |
| c7 | PNA | 34.0 ± 0.5 | 38.9 ± 1.3 | 30.1 ± 0.8 |

Transductive with the later days (as section 11):

| Config | Operator | F1 | Precision | Recall |
|---|---|---|---|---|
| c1 | GIN | 44.7 ± 0.6 | 60.1 ± 3.2 | 35.6 ± 0.5 |
| c1 | GATv2 | 40.7 ± 0.8 | 53.0 ± 3.5 | 33.1 ± 1.4 |
| c1 | Transformer | 39.8 ± 1.8 | 54.5 ± 10.4 | 32.2 ± 2.7 |
| c1 | PNA | 45.1 ± 2.4 | 57.5 ± 4.0 | 37.0 ± 1.7 |
| c2 | GIN | 55.3 ± 0.8 | 75.5 ± 6.1 | 43.9 ± 1.5 |
| c2 | GATv2 | 44.0 ± 1.5 | 53.3 ± 7.3 | 38.0 ± 2.2 |
| c2 | Transformer | 59.8 ± 1.1 | 80.5 ± 1.8 | 47.6 ± 1.1 |
| c2 | PNA | 61.3 ± 0.9 | 81.9 ± 3.0 | 49.0 ± 0.6 |
| c3 | GIN | 48.7 ± 0.3 | 62.0 ± 1.5 | 40.1 ± 0.3 |
| c3 | GATv2 | 46.4 ± 0.7 | 58.2 ± 4.2 | 38.7 ± 1.2 |
| c3 | Transformer | 45.6 ± 0.8 | 58.6 ± 5.7 | 37.6 ± 1.4 |
| c3 | PNA | 48.3 ± 1.9 | 60.3 ± 3.4 | 40.3 ± 1.3 |
| c4 | GIN | 57.2 ± 1.1 | 79.2 ± 3.4 | 44.8 ± 1.3 |
| c4 | GATv2 | 50.6 ± 1.2 | 63.1 ± 6.5 | 42.4 ± 1.3 |
| c4 | Transformer | 60.5 ± 1.1 | 80.5 ± 5.0 | 48.6 ± 1.2 |
| c4 | PNA | 61.4 ± 0.2 | 81.7 ± 2.4 | 49.2 ± 0.7 |
| c5 | GIN | 57.6 ± 1.4 | 74.6 ± 4.5 | 46.9 ± 1.2 |
| c5 | GATv2 | 50.5 ± 0.7 | 65.6 ± 2.0 | 41.1 ± 1.2 |
| c5 | Transformer | 60.9 ± 0.6 | 78.9 ± 4.4 | 49.7 ± 1.0 |
| c5 | PNA | 62.1 ± 0.7 | 83.0 ± 2.5 | 49.6 ± 1.3 |
| c6 | GIN | 50.5 ± 2.2 | 60.7 ± 7.8 | 43.5 ± 1.1 |
| c6 | GATv2 | 39.3 ± 0.8 | 41.1 ± 1.9 | 37.7 ± 1.4 |
| c6 | Transformer | 55.7 ± 0.9 | 69.9 ± 4.3 | 46.4 ± 1.3 |
| c6 | PNA | 58.7 ± 1.0 | 72.7 ± 3.5 | 49.2 ± 0.7 |
| c7 | GIN | 28.5 ± 0.9 | 29.1 ± 2.0 | 27.9 ± 0.8 |
| c7 | GATv2 | 20.7 ± 1.2 | 20.0 ± 3.8 | 22.2 ± 2.2 |
| c7 | Transformer | 21.1 ± 1.2 | 18.8 ± 2.8 | 24.5 ± 1.3 |
| c7 | PNA | 34.6 ± 1.3 | 38.3 ± 5.8 | 31.9 ± 1.8 |

Random split of the transactions (as section 12):

| Config | Operator | F1 | Precision | Recall |
|---|---|---|---|---|
| c1 | GIN | 48.7 ± 0.4 | 69.2 ± 2.6 | 37.6 ± 0.7 |
| c1 | GATv2 | 41.3 ± 0.2 | 55.6 ± 5.0 | 33.0 ± 1.6 |
| c1 | Transformer | 40.6 ± 0.5 | 60.1 ± 3.0 | 30.7 ± 0.2 |
| c1 | PNA | 49.8 ± 0.8 | 75.9 ± 2.5 | 37.1 ± 1.3 |
| c2 | GIN | 60.7 ± 0.3 | 83.3 ± 3.2 | 47.8 ± 1.0 |
| c2 | GATv2 | 49.6 ± 0.8 | 70.0 ± 3.9 | 38.4 ± 1.1 |
| c2 | Transformer | 61.6 ± 0.3 | 82.5 ± 2.4 | 49.1 ± 1.0 |
| c2 | PNA | 63.5 ± 0.4 | 86.6 ± 1.5 | 50.2 ± 0.8 |
| c3 | GIN | 53.4 ± 0.5 | 79.2 ± 2.9 | 40.3 ± 0.4 |
| c3 | GATv2 | 48.0 ± 0.5 | 60.4 ± 3.1 | 39.9 ± 0.7 |
| c3 | Transformer | 48.3 ± 0.3 | 63.7 ± 2.9 | 38.9 ± 0.9 |
| c3 | PNA | 54.4 ± 1.1 | 81.9 ± 2.1 | 40.8 ± 1.5 |
| c4 | GIN | 62.6 ± 0.5 | 86.9 ± 1.1 | 48.9 ± 0.9 |
| c4 | GATv2 | 54.9 ± 0.5 | 77.1 ± 2.8 | 42.7 ± 1.1 |
| c4 | Transformer | 62.4 ± 0.8 | 87.4 ± 2.5 | 48.5 ± 0.9 |
| c4 | PNA | 64.2 ± 0.1 | 89.1 ± 0.4 | 50.2 ± 0.1 |
| c5 | GIN | 61.3 ± 0.2 | 83.9 ± 1.6 | 48.3 ± 0.7 |
| c5 | GATv2 | 53.3 ± 0.6 | 75.1 ± 4.4 | 41.4 ± 1.7 |
| c5 | Transformer | 61.1 ± 0.7 | 83.2 ± 3.5 | 48.3 ± 0.7 |
| c5 | PNA | 63.8 ± 0.4 | 89.7 ± 1.5 | 49.5 ± 0.3 |
| c6 | GIN | 54.4 ± 0.7 | 75.3 ± 3.7 | 42.6 ± 1.2 |
| c6 | GATv2 | 41.3 ± 0.5 | 54.9 ± 3.5 | 33.2 ± 1.3 |
| c6 | Transformer | 56.7 ± 0.5 | 78.0 ± 1.8 | 44.6 ± 0.8 |
| c6 | PNA | 60.7 ± 0.7 | 81.0 ± 2.4 | 48.6 ± 1.2 |
| c7 | GIN | 31.9 ± 0.6 | 43.6 ± 6.5 | 25.4 ± 1.5 |
| c7 | GATv2 | 24.8 ± 1.1 | 33.0 ± 5.1 | 20.1 ± 0.8 |
| c7 | Transformer | 25.9 ± 0.7 | 35.5 ± 5.6 | 20.7 ± 1.8 |
| c7 | PNA | 35.8 ± 1.0 | 50.4 ± 4.6 | 27.8 ± 0.6 |

Random split of the laundering attempts (as section 13):

| Config | Operator | F1 | Precision | Recall |
|---|---|---|---|---|
| c1 | GIN | 46.6 ± 0.5 | 62.2 ± 3.5 | 37.3 ± 0.8 |
| c1 | GATv2 | 40.4 ± 0.6 | 55.5 ± 4.1 | 31.8 ± 0.6 |
| c1 | Transformer | 39.8 ± 0.2 | 57.7 ± 2.1 | 30.4 ± 0.5 |
| c1 | PNA | 50.1 ± 1.5 | 71.7 ± 5.2 | 38.6 ± 1.8 |
| c2 | GIN | 59.8 ± 0.8 | 84.8 ± 2.1 | 46.2 ± 1.3 |
| c2 | GATv2 | 47.9 ± 1.0 | 62.6 ± 4.9 | 39.0 ± 1.6 |
| c2 | Transformer | 61.8 ± 0.3 | 81.9 ± 2.3 | 49.6 ± 0.8 |
| c2 | PNA | 64.5 ± 0.5 | 83.8 ± 2.7 | 52.4 ± 0.7 |
| c3 | GIN | 52.4 ± 0.4 | 76.2 ± 1.9 | 39.9 ± 0.6 |
| c3 | GATv2 | 48.2 ± 0.6 | 64.8 ± 2.4 | 38.5 ± 0.8 |
| c3 | Transformer | 47.9 ± 0.3 | 59.5 ± 1.3 | 40.1 ± 0.5 |
| c3 | PNA | 54.1 ± 1.4 | 74.8 ± 2.2 | 42.3 ± 1.3 |
| c4 | GIN | 61.4 ± 0.4 | 84.8 ± 2.9 | 48.2 ± 1.1 |
| c4 | GATv2 | 54.9 ± 0.8 | 74.9 ± 1.9 | 43.4 ± 1.6 |
| c4 | Transformer | 63.6 ± 0.7 | 86.6 ± 3.4 | 50.3 ± 0.9 |
| c4 | PNA | 64.3 ± 0.5 | 86.3 ± 2.9 | 51.3 ± 0.6 |
| c5 | GIN | 60.7 ± 0.6 | 85.1 ± 2.4 | 47.2 ± 0.4 |
| c5 | GATv2 | 52.8 ± 0.5 | 70.8 ± 3.3 | 42.2 ± 1.0 |
| c5 | Transformer | 62.4 ± 0.5 | 84.1 ± 2.1 | 49.6 ± 0.9 |
| c5 | PNA | 64.7 ± 0.4 | 86.2 ± 1.1 | 51.8 ± 0.3 |
| c6 | GIN | 55.7 ± 0.6 | 77.8 ± 2.8 | 43.4 ± 1.5 |
| c6 | GATv2 | 43.7 ± 1.1 | 52.7 ± 5.4 | 37.5 ± 1.7 |
| c6 | Transformer | 58.1 ± 0.5 | 77.9 ± 3.5 | 46.3 ± 0.8 |
| c6 | PNA | 62.9 ± 0.3 | 81.7 ± 1.8 | 51.1 ± 0.4 |
| c7 | GIN | 31.6 ± 0.2 | 41.3 ± 3.7 | 25.8 ± 1.8 |
| c7 | GATv2 | 27.4 ± 0.8 | 32.1 ± 3.4 | 24.2 ± 1.3 |
| c7 | Transformer | 28.6 ± 0.5 | 34.0 ± 2.2 | 24.7 ± 0.6 |
| c7 | PNA | 37.9 ± 0.9 | 52.4 ± 4.8 | 29.9 ± 2.6 |

Split by community (as section 15):

| Config | Operator | F1 | Precision | Recall |
|---|---|---|---|---|
| c1 | GIN | 44.7 ± 0.6 | 66.5 ± 2.9 | 33.7 ± 0.5 |
| c1 | GATv2 | 41.7 ± 0.4 | 61.7 ± 3.1 | 31.5 ± 0.7 |
| c1 | Transformer | 40.9 ± 0.6 | 60.3 ± 3.5 | 31.1 ± 1.5 |
| c1 | PNA | 48.7 ± 1.1 | 71.6 ± 6.0 | 37.0 ± 1.1 |
| c2 | GIN | 54.5 ± 0.4 | 75.9 ± 2.2 | 42.5 ± 0.9 |
| c2 | GATv2 | 45.7 ± 0.6 | 69.1 ± 5.4 | 34.3 ± 1.8 |
| c2 | Transformer | 56.1 ± 0.9 | 76.2 ± 2.2 | 44.4 ± 1.0 |
| c2 | PNA | 59.2 ± 0.7 | 79.7 ± 2.9 | 47.1 ± 0.5 |
| c3 | GIN | 47.9 ± 0.7 | 70.3 ± 5.4 | 36.4 ± 1.1 |
| c3 | GATv2 | 44.3 ± 1.1 | 58.4 ± 3.4 | 35.8 ± 0.6 |
| c3 | Transformer | 43.4 ± 0.5 | 55.5 ± 2.9 | 35.8 ± 1.3 |
| c3 | PNA | 50.9 ± 0.9 | 74.1 ± 4.8 | 38.9 ± 1.6 |
| c4 | GIN | 55.9 ± 0.8 | 79.8 ± 4.9 | 43.1 ± 0.8 |
| c4 | GATv2 | 49.4 ± 0.7 | 70.1 ± 4.0 | 38.2 ± 0.9 |
| c4 | Transformer | 57.3 ± 0.9 | 79.3 ± 4.5 | 44.9 ± 0.5 |
| c4 | PNA | 58.8 ± 0.3 | 82.2 ± 2.8 | 45.7 ± 1.0 |
| c5 | GIN | 54.3 ± 0.5 | 73.6 ± 2.9 | 43.0 ± 0.8 |
| c5 | GATv2 | 48.6 ± 0.9 | 72.0 ± 2.3 | 36.7 ± 0.7 |
| c5 | Transformer | 56.9 ± 0.4 | 80.2 ± 2.1 | 44.1 ± 0.2 |
| c5 | PNA | 59.6 ± 0.2 | 84.8 ± 1.9 | 46.0 ± 0.7 |
| c6 | GIN | 47.2 ± 0.8 | 63.0 ± 3.7 | 37.8 ± 0.5 |
| c6 | GATv2 | 35.5 ± 0.5 | 46.4 ± 2.6 | 28.8 ± 0.7 |
| c6 | Transformer | 51.1 ± 0.9 | 72.6 ± 3.2 | 39.5 ± 0.8 |
| c6 | PNA | 57.8 ± 0.3 | 81.2 ± 3.0 | 44.9 ± 0.7 |
| c7 | GIN | 26.3 ± 0.4 | 39.4 ± 4.6 | 19.9 ± 1.2 |
| c7 | GATv2 | 19.0 ± 0.4 | 19.4 ± 1.7 | 18.8 ± 1.4 |
| c7 | Transformer | 20.2 ± 0.8 | 20.1 ± 1.6 | 20.4 ± 1.0 |
| c7 | PNA | 32.6 ± 0.8 | 43.1 ± 2.8 | 26.3 ± 1.8 |

## 19. Elliptic++ with five seeds

`outputs/five_seeds/elliptic/train/<model>/<run>/seed-<42..46>/`, `outputs/five_seeds/elliptic/rescore/`. The grid of
section 8 with seeds 42 to 46, and the same experiments as on HI-Small: 700 training runs. The inductive, transductive
and later-steps grids ran on Leonardo (420), the random and the community split on Kaggle (280). Fixed architecture,
32-bit. The later steps are time steps 43-49, neighbours only, never scored. There is no split by laundering attempt:
the files name no attempts. A score is per transaction (section 8). Mean ± standard deviation over the seeds; "(4/5)"
as in section 18.

### Test PR-AUC

Inductive:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 76.6 ± 4.3 | 70.0 ± 3.3 | 57.7 ± 4.9 | 72.9 ± 4.2 |
| c2 | base | base | 83.8 ± 0.7 | 71.3 ± 5.0 | 79.6 ± 0.6 | 86.6 ± 0.9 |
| c3 | none | base + GFP | 84.6 ± 0.0 | 83.1 ± 0.3 | 83.8 ± 0.3 | 82.6 ± 0.6 |
| c4 | base + GFP | base + GFP | 85.6 ± 0.2 | 83.2 ± 0.1 | 78.7 ± 2.2 | 83.8 ± 0.8 |
| c5 | base | base + GFP | 85.2 ± 0.6 | 83.4 ± 0.2 | 84.9 ± 0.9 | 85.7 ± 0.8 |
| c6 | base | GFP | 85.6 ± 0.8 | 81.1 ± 0.3 | 84.7 ± 1.1 | 86.3 ± 0.8 |
| c7 | none | GFP | 82.9 ± 0.8 | 81.0 ± 0.1 | 82.4 ± 0.2 | 80.5 ± 0.5 |

Transductive:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 79.0 ± 1.6 | 72.6 ± 1.6 | 58.2 ± 2.9 | 67.5 ± 2.4 |
| c2 | base | base | 86.2 ± 0.4 | 73.7 ± 0.7 | 80.6 ± 0.7 | 85.7 ± 0.7 |
| c3 | none | base + GFP | 84.6 ± 0.3 | 83.2 ± 0.2 | 83.7 ± 0.2 | 65.7 ± 5.5 |
| c4 | base + GFP | base + GFP | 85.9 ± 0.1 | 83.3 ± 0.2 | 76.6 ± 1.9 | 84.6 ± 0.9 |
| c5 | base | base + GFP | 86.1 ± 0.9 | 83.3 ± 0.3 | 85.1 ± 0.5 | 86.3 ± 0.5 |
| c6 | base | GFP | 86.9 ± 0.3 | 81.0 ± 0.1 | 85.2 ± 0.8 | 86.3 ± 0.9 |
| c7 | none | GFP | 83.3 ± 0.2 | 81.0 ± 0.2 | 82.4 ± 0.3 | 72.9 ± 4.7 |

Transductive with the later steps:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 79.7 ± 1.4 | 72.9 ± 1.1 | 58.1 ± 2.4 | 73.8 ± 2.0 |
| c2 | base | base | 86.5 ± 0.1 | 71.6 ± 4.1 | 81.0 ± 0.7 | 86.1 ± 1.1 |
| c3 | none | base + GFP | 85.9 ± 0.1 | 83.2 ± 0.1 | 84.0 ± 0.2 | 76.5 ± 3.1 |
| c4 | base + GFP | base + GFP | 86.5 ± 0.4 | 83.2 ± 0.2 | 77.2 ± 1.3 | 84.0 ± 0.4 |
| c5 | base | base + GFP | 86.5 ± 0.6 | 83.4 ± 0.3 | 85.6 ± 0.3 | 86.0 ± 0.5 |
| c6 | base | GFP | 87.0 ± 0.0 | 81.1 ± 0.2 | 84.0 ± 2.1 | 86.0 ± 0.8 |
| c7 | none | GFP | 85.2 ± 0.1 | 81.2 ± 0.3 | 82.4 ± 0.2 | 70.7 ± 7.7 |

Random split of the transactions, with the later steps:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 86.3 ± 0.3 | 72.8 ± 0.1 | 68.1 ± 1.8 | 87.1 ± 0.4 |
| c2 | base | base | 93.3 ± 0.2 | 71.7 ± 1.7 | 92.5 ± 0.1 | 94.3 ± 0.3 |
| c3 | none | base + GFP | 91.8 ± 0.1 | 90.3 ± 0.2 | 90.6 ± 0.3 | 91.2 ± 0.2 |
| c4 | base + GFP | base + GFP | 92.2 ± 0.2 | 90.3 ± 0.3 | 93.7 ± 0.4 | 94.2 ± 0.2 |
| c5 | base | base + GFP | 93.9 ± 0.1 | 90.1 ± 0.2 | 94.1 ± 0.1 | 94.6 ± 0.1 |
| c6 | base | GFP | 93.6 ± 0.3 | 87.8 ± 0.2 | 93.9 ± 0.1 | 94.7 ± 0.1 |
| c7 | none | GFP | 90.5 ± 0.2 | 87.8 ± 0.3 | 88.4 ± 0.2 | 89.4 ± 0.3 |

Split by community, with the later steps:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 71.8 ± 2.0 | 71.8 ± 1.2 | 59.4 ± 4.6 | 72.8 ± 1.5 |
| c2 | base | base | 88.9 ± 0.5 | 69.5 ± 4.6 | 88.1 ± 0.2 | 89.8 ± 0.9 |
| c3 | none | base + GFP | 83.9 ± 1.1 | 83.4 ± 0.1 | 83.0 ± 0.4 | 84.7 ± 1.1 |
| c4 | base + GFP | base + GFP | 82.1 ± 1.3 | 83.1 ± 0.3 | 88.8 ± 0.5 | 89.8 ± 0.5 |
| c5 | base | base + GFP | 89.5 ± 0.5 | 83.1 ± 0.3 | 90.0 ± 0.2 | 89.5 ± 1.2 |
| c6 | base | GFP | 89.5 ± 0.6 | 76.8 ± 0.7 | 89.9 ± 0.3 | 90.1 ± 0.2 |
| c7 | none | GFP | 81.9 ± 0.6 | 76.3 ± 0.7 | 78.0 ± 0.6 | 81.8 ± 1.7 |

- Inductive, best configuration of each operator: PNA c2 86.6, GIN c4 and c6 85.6, Transformer c5 84.9, GATv2 c5 83.4.
  LightGBM on the baseline + GFP columns has 82.7 (one run, section 8).
- The seeds differ most on c1 (up to 4.9 points), for GATv2 on c2 (up to 5.0) and for PNA on c3 and c7 in the
  transductive settings (up to 7.7).

### The settings

Mean change over c1 to c7, test PR-AUC. The first two rows score the same test transactions. The random and the community
split have other test sets (11.1% and 8.7% illicit, against 9.3%), so their rows are not like for like.

| Change | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| Transductive against inductive | +1.1 | +0.7 | +0.0 | −4.2 |
| + later steps against transductive | +0.8 | −0.2 | +0.1 | +2.0 |
| Random transactions against later steps | +6.3 | +4.9 | +9.9 | +11.8 |
| Communities against later steps | −1.4 | −1.8 | +3.6 | +5.0 |

Transductive against inductive, per configuration:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | +2.4 (2/5) | +2.7 (4/5) | +0.6 (3/5) | −5.4 (1/5) |
| c2 | base | base | +2.3 (5/5) | +2.4 (3/5) | +1.0 (4/5) | −0.9 (1/5) |
| c3 | none | base + GFP | −0.0 (3/5) | +0.1 (3/5) | −0.1 (1/5) | −16.8 (0/5) |
| c4 | base + GFP | base + GFP | +0.4 (5/5) | +0.0 (3/5) | −2.1 (2/5) | +0.8 (4/5) |
| c5 | base | base + GFP | +0.8 (3/5) | −0.1 (1/5) | +0.3 (4/5) | +0.5 (3/5) |
| c6 | base | GFP | +1.3 (5/5) | −0.1 (1/5) | +0.4 (4/5) | −0.0 (2/5) |
| c7 | none | GFP | +0.4 (3/5) | +0.0 (4/5) | +0.0 (3/5) | −7.6 (0/5) |

- The transductive setting changes little, apart from PNA on c1, c3 and c7, where the messages carry no edge features:
  it scores 5 to 17 points lower. We have not found the reason.
- With the later steps, PNA gets that loss back on c1 and most of it on c3, but not on c7. Elsewhere they change little.
- On average the random split scores highest for every operator. The community split raises the Transformer and PNA and
  lowers GIN and GATv2.
  On HI-Small the community split lowers every operator (section 18).

### What the GFP features add

c4 against c2 (GFP in message passing and at the classifier):

| Setting | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| Inductive | +1.7 (5/5) | +11.9 (5/5) | −0.9 (2/5) | −2.9 (0/5) |
| Transductive | −0.2 (1/5) | +9.6 (5/5) | −3.9 (0/5) | −1.2 (1/5) |
| + later steps | +0.1 (3/5) | +11.6 (5/5) | −3.7 (0/5) | −2.1 (0/5) |
| Random transactions | −1.1 (0/5) | +18.5 (5/5) | +1.2 (5/5) | −0.1 (2/5) |
| Communities | −6.8 (0/5) | +13.5 (5/5) | +0.7 (5/5) | −0.0 (3/5) |

c5 against c2 (GFP at the classifier only):

| Setting | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| Inductive | +1.4 (5/5) | +12.1 (5/5) | +5.3 (5/5) | −0.9 (1/5) |
| Transductive | −0.1 (3/5) | +9.7 (5/5) | +4.5 (5/5) | +0.5 (3/5) |
| + later steps | −0.0 (3/5) | +11.8 (5/5) | +4.6 (5/5) | −0.1 (2/5) |
| Random transactions | +0.6 (5/5) | +18.4 (5/5) | +1.7 (5/5) | +0.3 (4/5) |
| Communities | +0.6 (4/5) | +13.5 (5/5) | +1.8 (5/5) | −0.3 (2/5) |

c3 against c1 (GFP at the classifier, no edge features in message passing):

| Setting | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|
| Inductive | +8.0 (5/5) | +13.2 (5/5) | +26.1 (5/5) | +9.7 (5/5) |
| Transductive | +5.6 (5/5) | +10.6 (5/5) | +25.5 (5/5) | −1.7 (2/5) |
| + later steps | +6.2 (5/5) | +10.3 (5/5) | +25.9 (5/5) | +2.7 (4/5) |
| Random transactions | +5.5 (5/5) | +17.4 (5/5) | +22.5 (5/5) | +4.1 (5/5) |
| Communities | +12.2 (5/5) | +11.6 (5/5) | +23.6 (5/5) | +11.9 (5/5) |

- When the messages carry no edge features, GFP at the classifier helps every operator, apart from PNA in the
  transductive setting.
- When the messages carry the baseline columns, GFP still helps GATv2 in every setting and the Transformer at the
  classifier (c5). For GIN and PNA it changes at most 1.4 points at the classifier.
- GFP inside message passing (c4) does not help GIN and PNA in most settings, and lowers the Transformer in the
  two transductive settings with the temporal split.

### GATv2 cannot use the graph on Elliptic++

Every wallet has the same single input value (`prepare_data.py` gives the wallets one constant column). In GATv2 the edge features
only set the attention weights, and the weights of a wallet sum to 1. An average of identical vectors is the same vector,
whatever the edges are. So GATv2 scores a transaction from its own columns alone, like a classifier without a graph.
Checked on `test_graph.pt` (697,242 equal rows) and on a small random graph: other edges change the output of the
Transformer layer (it adds the edge features to the message) but not that of the GATv2 layer. This is why c3, c4 and c5
of GATv2 are level in every setting, and why the later steps do not change its scores. On HI-Small the accounts have
different types, so this does not apply there.

### Later steps in the test graph

The trained inductive models score the test set again with time steps 43-49 as neighbours (140 runs on Kaggle). Test
PR-AUC; in brackets the mean change against without, and in how many seeds it is above zero:

| Config | Message passing | Classifier | GIN | GATv2 | Transformer | PNA |
|---|---|---|---|---|---|---|
| c1 | none | base | 76.8 ± 4.4 (+0.2, 4/5) | 70.0 ± 3.3 (+0.0, 0/5) | 57.8 ± 4.9 (+0.1, 5/5) | 71.5 ± 4.0 (−1.0, 0/5) |
| c2 | base | base | 84.0 ± 0.5 (+0.2, 4/5) | 71.3 ± 5.0 (−0.0, 0/5) | 79.4 ± 0.7 (−0.1, 1/5) | 86.1 ± 0.9 (−0.5, 0/5) |
| c3 | none | base + GFP | 85.9 ± 0.1 (+1.3, 5/5) | 83.1 ± 0.3 (+0.0, 0/5) | 83.9 ± 0.3 (+0.1, 5/5) | 82.5 ± 0.5 (−0.1, 2/5) |
| c4 | base + GFP | base + GFP | 86.3 ± 0.2 (+0.8, 5/5) | 83.2 ± 0.1 (+0.0, 0/5) | 79.3 ± 2.1 (+0.6, 5/5) | 83.1 ± 1.6 (+1.3, 4/5) |
| c5 | base | base + GFP | 85.4 ± 0.6 (+0.1, 4/5) | 83.4 ± 0.2 (+0.0, 0/5) | 85.0 ± 0.7 (+0.1, 2/5) | 85.2 ± 0.7 (−0.6, 0/5) |
| c6 | base | GFP | 85.7 ± 0.8 (+0.1, 4/5) | 81.1 ± 0.3 (−0.0, 0/5) | 84.7 ± 0.9 (+0.0, 2/5) | 85.9 ± 0.7 (−0.4, 0/5) |
| c7 | none | GFP | 84.6 ± 0.7 (+1.7, 5/5) | 81.0 ± 0.1 (+0.0, 0/5) | 82.5 ± 0.2 (+0.1, 5/5) | 80.9 ± 0.2 (+0.5, 5/5) |

- The change is small: GIN +0.6 on average, the Transformer +0.1, PNA −0.1, GATv2 none.
- PNA scores depend on the neighbours that are sampled. PNA c4 seed 45 was saved with 84.7 and scored 75.1 when repeated
  with another sample: 130 licit transactions sent by one wallet moved to the top of the ranking together. PNA c1 moved by
  up to 1.7 points. Every other model repeats within 0.6 points. The +1.3 of PNA c4 comes from this one seed.

### F1, precision and recall

The threshold is chosen on validation, per run.

Inductive:

| Config | Operator | F1 | Precision | Recall |
|---|---|---|---|---|
| c1 | GIN | 62.8 ± 12.3 | 58.8 ± 21.3 | 74.2 ± 7.9 |
| c1 | GATv2 | 70.8 ± 2.7 | 77.0 ± 7.9 | 65.8 ± 1.1 |
| c1 | Transformer | 58.8 ± 5.2 | 49.1 ± 7.9 | 74.3 ± 0.6 |
| c1 | PNA | 65.6 ± 4.1 | 61.4 ± 6.7 | 70.9 ± 2.9 |
| c2 | GIN | 75.6 ± 1.5 | 73.3 ± 3.1 | 78.0 ± 1.1 |
| c2 | GATv2 | 72.0 ± 4.4 | 81.0 ± 11.4 | 65.4 ± 1.3 |
| c2 | Transformer | 70.8 ± 1.5 | 68.4 ± 4.2 | 73.7 ± 2.1 |
| c2 | PNA | 80.6 ± 2.2 | 80.7 ± 4.3 | 80.6 ± 0.9 |
| c3 | GIN | 78.4 ± 0.6 | 77.5 ± 1.7 | 79.4 ± 0.6 |
| c3 | GATv2 | 76.8 ± 0.5 | 75.8 ± 1.7 | 77.8 ± 0.9 |
| c3 | Transformer | 78.3 ± 1.1 | 79.3 ± 3.2 | 77.5 ± 1.3 |
| c3 | PNA | 68.7 ± 10.7 | 63.2 ± 19.0 | 79.8 ± 4.9 |
| c4 | GIN | 78.2 ± 0.8 | 76.4 ± 2.0 | 80.1 ± 0.6 |
| c4 | GATv2 | 77.0 ± 0.4 | 75.9 ± 0.9 | 78.2 ± 0.4 |
| c4 | Transformer | 66.0 ± 9.1 | 59.8 ± 16.3 | 77.1 ± 4.4 |
| c4 | PNA | 71.2 ± 7.5 | 65.2 ± 14.8 | 81.1 ± 3.5 |
| c5 | GIN | 77.6 ± 2.3 | 75.7 ± 5.1 | 79.7 ± 0.9 |
| c5 | GATv2 | 77.3 ± 0.7 | 76.3 ± 2.1 | 78.3 ± 1.1 |
| c5 | Transformer | 73.2 ± 6.1 | 67.7 ± 11.2 | 81.0 ± 3.2 |
| c5 | PNA | 79.9 ± 1.9 | 80.7 ± 4.3 | 79.2 ± 2.0 |
| c6 | GIN | 79.4 ± 1.3 | 79.3 ± 3.5 | 79.6 ± 1.7 |
| c6 | GATv2 | 75.6 ± 0.8 | 77.3 ± 3.2 | 74.2 ± 2.0 |
| c6 | Transformer | 70.2 ± 1.9 | 61.4 ± 3.6 | 82.0 ± 1.7 |
| c6 | PNA | 81.7 ± 1.4 | 84.3 ± 1.9 | 79.3 ± 1.5 |
| c7 | GIN | 79.3 ± 1.9 | 81.6 ± 4.3 | 77.2 ± 2.3 |
| c7 | GATv2 | 75.6 ± 0.3 | 79.0 ± 2.5 | 72.7 ± 2.0 |
| c7 | Transformer | 77.6 ± 0.4 | 80.1 ± 1.7 | 75.4 ± 0.8 |
| c7 | PNA | 76.8 ± 0.6 | 80.7 ± 8.3 | 74.0 ± 5.3 |

Transductive:

| Config | Operator | F1 | Precision | Recall |
|---|---|---|---|---|
| c1 | GIN | 69.3 ± 4.8 | 67.9 ± 11.9 | 72.5 ± 5.4 |
| c1 | GATv2 | 73.1 ± 1.0 | 83.7 ± 3.4 | 64.9 ± 0.5 |
| c1 | Transformer | 57.1 ± 3.4 | 47.4 ± 3.9 | 72.0 ± 2.6 |
| c1 | PNA | 68.8 ± 3.2 | 67.4 ± 7.2 | 70.9 ± 2.8 |
| c2 | GIN | 79.0 ± 1.2 | 79.8 ± 3.6 | 78.3 ± 1.8 |
| c2 | GATv2 | 73.9 ± 0.9 | 85.9 ± 3.0 | 64.8 ± 0.5 |
| c2 | Transformer | 74.9 ± 1.0 | 79.5 ± 3.4 | 70.9 ± 1.7 |
| c2 | PNA | 81.9 ± 0.6 | 87.8 ± 1.0 | 76.8 ± 1.5 |
| c3 | GIN | 78.4 ± 0.7 | 77.1 ± 2.0 | 79.7 ± 0.6 |
| c3 | GATv2 | 76.6 ± 0.5 | 75.0 ± 1.6 | 78.3 ± 0.7 |
| c3 | Transformer | 77.7 ± 0.7 | 77.4 ± 2.0 | 78.1 ± 0.7 |
| c3 | PNA | 66.6 ± 6.1 | 59.2 ± 9.4 | 77.1 ± 1.8 |
| c4 | GIN | 79.8 ± 0.8 | 81.3 ± 4.3 | 78.5 ± 2.4 |
| c4 | GATv2 | 76.8 ± 1.2 | 75.6 ± 3.2 | 78.2 ± 1.1 |
| c4 | Transformer | 72.9 ± 3.3 | 78.2 ± 8.0 | 68.9 ± 4.5 |
| c4 | PNA | 79.6 ± 1.0 | 80.8 ± 1.9 | 78.5 ± 1.1 |
| c5 | GIN | 78.2 ± 1.8 | 75.4 ± 3.5 | 81.4 ± 0.8 |
| c5 | GATv2 | 77.3 ± 0.6 | 76.6 ± 1.6 | 78.0 ± 1.1 |
| c5 | Transformer | 79.6 ± 1.4 | 83.9 ± 5.2 | 75.9 ± 2.0 |
| c5 | PNA | 82.4 ± 1.2 | 87.8 ± 2.4 | 77.7 ± 1.1 |
| c6 | GIN | 81.2 ± 0.5 | 82.9 ± 3.0 | 79.6 ± 2.0 |
| c6 | GATv2 | 75.6 ± 0.7 | 78.5 ± 3.8 | 73.2 ± 2.2 |
| c6 | Transformer | 78.5 ± 1.7 | 79.5 ± 5.6 | 77.7 ± 2.3 |
| c6 | PNA | 82.1 ± 1.0 | 86.5 ± 2.1 | 78.1 ± 1.4 |
| c7 | GIN | 80.5 ± 1.5 | 82.7 ± 4.5 | 78.5 ± 1.2 |
| c7 | GATv2 | 75.7 ± 0.7 | 78.3 ± 3.8 | 73.4 ± 2.3 |
| c7 | Transformer | 77.1 ± 0.8 | 78.1 ± 2.5 | 76.1 ± 1.6 |
| c7 | PNA | 68.2 ± 8.7 | 63.6 ± 14.0 | 76.0 ± 3.1 |

Transductive with the later steps:

| Config | Operator | F1 | Precision | Recall |
|---|---|---|---|---|
| c1 | GIN | 63.2 ± 12.1 | 56.8 ± 19.9 | 78.0 ± 7.0 |
| c1 | GATv2 | 73.3 ± 0.8 | 84.3 ± 2.6 | 64.9 ± 0.3 |
| c1 | Transformer | 57.3 ± 4.1 | 47.9 ± 5.9 | 72.0 ± 2.8 |
| c1 | PNA | 69.6 ± 2.3 | 67.4 ± 5.1 | 72.2 ± 1.3 |
| c2 | GIN | 79.2 ± 3.2 | 79.3 ± 7.7 | 79.7 ± 2.3 |
| c2 | GATv2 | 72.5 ± 3.1 | 81.4 ± 10.8 | 66.2 ± 3.5 |
| c2 | Transformer | 74.0 ± 1.5 | 75.9 ± 5.3 | 72.5 ± 2.4 |
| c2 | PNA | 81.9 ± 1.9 | 85.0 ± 3.0 | 79.0 ± 1.8 |
| c3 | GIN | 79.1 ± 0.4 | 77.6 ± 1.3 | 80.6 ± 0.6 |
| c3 | GATv2 | 77.0 ± 0.3 | 75.9 ± 0.5 | 78.2 ± 0.2 |
| c3 | Transformer | 78.0 ± 1.0 | 77.8 ± 2.8 | 78.2 ± 0.9 |
| c3 | PNA | 72.5 ± 2.3 | 68.7 ± 5.7 | 77.1 ± 3.5 |
| c4 | GIN | 80.2 ± 1.0 | 81.2 ± 2.0 | 79.2 ± 0.9 |
| c4 | GATv2 | 77.0 ± 0.7 | 76.6 ± 1.6 | 77.5 ± 0.6 |
| c4 | Transformer | 72.8 ± 2.4 | 76.7 ± 7.0 | 69.6 ± 2.0 |
| c4 | PNA | 79.7 ± 1.7 | 81.2 ± 4.3 | 78.3 ± 1.2 |
| c5 | GIN | 78.5 ± 1.3 | 75.3 ± 3.5 | 82.1 ± 1.5 |
| c5 | GATv2 | 77.4 ± 0.4 | 76.8 ± 0.8 | 77.9 ± 0.5 |
| c5 | Transformer | 80.2 ± 1.3 | 84.3 ± 3.5 | 76.5 ± 1.0 |
| c5 | PNA | 82.5 ± 1.1 | 87.9 ± 1.7 | 77.7 ± 1.0 |
| c6 | GIN | 80.3 ± 0.4 | 79.3 ± 1.1 | 81.3 ± 0.7 |
| c6 | GATv2 | 75.5 ± 1.1 | 77.0 ± 3.7 | 74.1 ± 1.5 |
| c6 | Transformer | 76.8 ± 3.6 | 78.4 ± 6.8 | 75.6 ± 2.8 |
| c6 | PNA | 82.6 ± 0.8 | 87.1 ± 2.2 | 78.5 ± 1.2 |
| c7 | GIN | 81.6 ± 0.4 | 84.4 ± 1.5 | 79.1 ± 0.8 |
| c7 | GATv2 | 76.1 ± 0.3 | 78.8 ± 2.0 | 73.6 ± 1.3 |
| c7 | Transformer | 78.0 ± 0.8 | 81.6 ± 1.4 | 74.7 ± 1.2 |
| c7 | PNA | 72.6 ± 3.1 | 71.3 ± 7.4 | 74.6 ± 2.5 |

Random split of the transactions, with the later steps:

| Config | Operator | F1 | Precision | Recall |
|---|---|---|---|---|
| c1 | GIN | 80.4 ± 0.4 | 87.6 ± 1.6 | 74.3 ± 0.8 |
| c1 | GATv2 | 71.2 ± 0.5 | 75.3 ± 1.4 | 67.4 ± 0.2 |
| c1 | Transformer | 62.2 ± 2.8 | 67.5 ± 8.1 | 59.0 ± 8.2 |
| c1 | PNA | 81.7 ± 0.7 | 92.6 ± 2.2 | 73.1 ± 1.9 |
| c2 | GIN | 87.0 ± 0.5 | 93.6 ± 2.6 | 81.3 ± 1.7 |
| c2 | GATv2 | 71.4 ± 1.2 | 76.7 ± 4.3 | 66.9 ± 1.4 |
| c2 | Transformer | 86.5 ± 0.5 | 93.3 ± 2.4 | 80.8 ± 2.0 |
| c2 | PNA | 89.3 ± 0.1 | 93.2 ± 1.2 | 85.8 ± 0.9 |
| c3 | GIN | 85.9 ± 0.3 | 91.2 ± 1.6 | 81.2 ± 0.8 |
| c3 | GATv2 | 85.0 ± 0.3 | 91.7 ± 1.0 | 79.2 ± 1.1 |
| c3 | Transformer | 85.4 ± 0.5 | 92.9 ± 2.1 | 79.1 ± 2.1 |
| c3 | PNA | 85.8 ± 0.2 | 92.2 ± 1.9 | 80.2 ± 1.2 |
| c4 | GIN | 86.8 ± 0.1 | 93.6 ± 0.5 | 81.0 ± 0.4 |
| c4 | GATv2 | 84.9 ± 0.4 | 90.3 ± 1.6 | 80.2 ± 0.5 |
| c4 | Transformer | 88.7 ± 0.5 | 93.1 ± 1.0 | 84.8 ± 0.8 |
| c4 | PNA | 89.2 ± 0.3 | 93.1 ± 0.7 | 85.6 ± 0.3 |
| c5 | GIN | 88.1 ± 0.4 | 93.1 ± 1.6 | 83.6 ± 0.9 |
| c5 | GATv2 | 84.9 ± 0.2 | 91.4 ± 0.5 | 79.3 ± 0.4 |
| c5 | Transformer | 88.4 ± 0.2 | 93.4 ± 1.5 | 83.9 ± 1.4 |
| c5 | PNA | 89.6 ± 0.3 | 94.3 ± 1.2 | 85.3 ± 0.6 |
| c6 | GIN | 87.9 ± 0.4 | 94.2 ± 1.2 | 82.5 ± 1.3 |
| c6 | GATv2 | 82.4 ± 0.2 | 87.5 ± 2.3 | 77.9 ± 1.8 |
| c6 | Transformer | 88.1 ± 0.3 | 93.1 ± 1.4 | 83.7 ± 1.3 |
| c6 | PNA | 89.7 ± 0.2 | 94.2 ± 0.7 | 85.6 ± 0.2 |
| c7 | GIN | 84.5 ± 0.2 | 90.5 ± 1.6 | 79.3 ± 1.4 |
| c7 | GATv2 | 82.3 ± 0.4 | 88.2 ± 1.9 | 77.2 ± 2.0 |
| c7 | Transformer | 83.0 ± 0.3 | 91.7 ± 1.1 | 75.9 ± 1.3 |
| c7 | PNA | 83.6 ± 0.7 | 92.6 ± 2.8 | 76.3 ± 2.6 |

Split by community, with the later steps:

| Config | Operator | F1 | Precision | Recall |
|---|---|---|---|---|
| c1 | GIN | 56.6 ± 1.8 | 45.3 ± 2.6 | 75.6 ± 1.0 |
| c1 | GATv2 | 70.6 ± 0.7 | 68.6 ± 1.8 | 72.7 ± 0.7 |
| c1 | Transformer | 52.5 ± 5.9 | 44.8 ± 13.1 | 71.4 ± 14.9 |
| c1 | PNA | 69.6 ± 1.6 | 68.6 ± 3.3 | 70.6 ± 0.8 |
| c2 | GIN | 81.2 ± 1.1 | 79.8 ± 2.5 | 82.7 ± 1.0 |
| c2 | GATv2 | 68.8 ± 2.6 | 64.5 ± 6.1 | 74.2 ± 2.8 |
| c2 | Transformer | 80.0 ± 1.4 | 77.9 ± 3.9 | 82.3 ± 1.6 |
| c2 | PNA | 82.8 ± 1.5 | 81.1 ± 2.7 | 84.6 ± 1.3 |
| c3 | GIN | 75.2 ± 2.2 | 69.5 ± 4.2 | 81.9 ± 0.8 |
| c3 | GATv2 | 72.8 ± 0.9 | 66.1 ± 1.8 | 80.9 ± 0.5 |
| c3 | Transformer | 72.8 ± 0.8 | 67.3 ± 1.7 | 79.2 ± 1.2 |
| c3 | PNA | 76.2 ± 1.7 | 73.0 ± 3.1 | 79.7 ± 1.6 |
| c4 | GIN | 69.0 ± 3.3 | 61.9 ± 5.3 | 78.1 ± 0.9 |
| c4 | GATv2 | 71.9 ± 0.8 | 65.2 ± 1.7 | 80.2 ± 0.7 |
| c4 | Transformer | 80.8 ± 1.9 | 78.6 ± 3.5 | 83.3 ± 1.1 |
| c4 | PNA | 82.7 ± 2.0 | 81.4 ± 3.9 | 84.2 ± 0.5 |
| c5 | GIN | 82.1 ± 1.6 | 80.2 ± 3.3 | 84.2 ± 0.5 |
| c5 | GATv2 | 72.0 ± 0.9 | 65.3 ± 1.6 | 80.3 ± 0.3 |
| c5 | Transformer | 82.4 ± 0.7 | 79.8 ± 1.2 | 85.2 ± 0.3 |
| c5 | PNA | 82.3 ± 2.5 | 80.2 ± 4.1 | 84.7 ± 1.2 |
| c6 | GIN | 82.4 ± 1.2 | 81.3 ± 1.8 | 83.6 ± 0.6 |
| c6 | GATv2 | 67.1 ± 1.3 | 59.8 ± 2.6 | 76.5 ± 0.8 |
| c6 | Transformer | 81.9 ± 0.6 | 79.0 ± 1.1 | 85.0 ± 0.6 |
| c6 | PNA | 84.0 ± 1.1 | 82.8 ± 2.6 | 85.2 ± 0.7 |
| c7 | GIN | 74.8 ± 0.8 | 71.6 ± 1.8 | 78.4 ± 0.4 |
| c7 | GATv2 | 66.5 ± 1.6 | 58.8 ± 3.1 | 76.8 ± 1.2 |
| c7 | Transformer | 68.1 ± 1.3 | 62.7 ± 2.2 | 74.5 ± 0.6 |
| c7 | PNA | 75.7 ± 1.7 | 73.5 ± 3.2 | 78.2 ± 1.4 |

## 20. Explanations of 13 laundering attempts, and what no model finds

### First and last transaction of 13 attempts

`outputs/explanations_first_last/`, `notebooks/explanations_first_last.ipynb` (the pictures), `notebooks/explanations_first_last_runs.ipynb`
(Kaggle). Chosen attempts of every typology with their first and last transaction in validation or test, to show found and missed
cases: examples, not a sample. PNA c2 in four settings with GNNExplainer (five models, two random starts each), and LightGBM on the 93
columns with SHAP (the five models of section 17, trained on train only). Mean score of the five models (0 = licit, 100 =
laundering); in brackets, how many of the five find the transaction. The last column counts the laundering transactions PNA sees
around it in the inductive setting. An inductive validation never sees the later days, so its first two columns are equal.

| # | Attempt (transactions) | Transaction | Set | Inductive | Inductive, later days at test | Transductive | + later days | LightGBM | Laundering seen |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Fan-in (11) | first | validation | 99 (5) | 99 (5) | 99 (5) | 98 (5) | 50 (5) | 4 |
|  |  | last | test | 100 (5) | 100 (5) | 100 (5) | 100 (5) | 99 (5) | 10 |
| 2 | Fan-out (6) | first | validation | 97 (5) | 97 (5) | 97 (5) | 97 (5) | 94 (5) | 0 |
|  |  | last | test | 100 (5) | 100 (5) | 100 (5) | 100 (5) | 80 (5) | 0 |
| 3 | Scatter-gather (6) | first | validation | 99 (5) | 99 (5) | 99 (5) | 98 (5) | 97 (5) | 0 |
|  |  | last | test | 100 (5) | 100 (5) | 100 (5) | 100 (5) | 94 (5) | 5 |
| 4 | Cycle (7) | first | validation | 98 (5) | 98 (5) | 99 (5) | 99 (5) | 83 (5) | 0 |
|  |  | last | test | 99 (5) | 99 (5) | 97 (5) | 97 (5) | 55 (5) | 2 |
| 5 | Bipartite (9) | first | test | 99 (5) | 99 (5) | 99 (5) | 99 (5) | 12 (0) | 0 |
|  |  | last | test | 77 (4) | 77 (4) | 68 (4) | 76 (4) | 4 (0) | 0 |
| 6 | Gather-scatter (2) | first | test | 95 (5) | 95 (5) | 95 (5) | 96 (5) | 92 (5) | 45 |
|  |  | last | test | 99 (5) | 99 (5) | 99 (5) | 99 (5) | 22 (1) | 45 |
| 7 | Bipartite (8) | first | validation | 0 (0) | 0 (0) | 3 (0) | 1 (0) | 0 (0) | 0 |
|  |  | last | test | 97 (5) | 97 (5) | 98 (5) | 97 (5) | 87 (5) | 1 |
| 8 | Random (10) | first | validation | 42 (0) | 42 (0) | 44 (0) | 43 (0) | 12 (0) | 0 |
|  |  | last | test | 100 (5) | 100 (5) | 100 (5) | 100 (5) | 84 (5) | 2 |
| 9 | Stack (16) | first | validation | 19 (0) | 19 (0) | 18 (0) | 20 (0) | 10 (0) | 0 |
|  |  | last | test | 100 (5) | 100 (5) | 100 (5) | 100 (5) | 54 (4) | 1 |
| 10 | Fan-in (2) | first | test | 27 (0) | 27 (0) | 20 (0) | 11 (0) | 8 (0) | 1 |
|  |  | last | test | 100 (5) | 100 (5) | 100 (5) | 100 (5) | 89 (5) | 1 |
| 11 | Cycle (5) | first | validation | 93 (5) | 93 (5) | 87 (5) | 90 (5) | 24 (2) | 0 |
|  |  | last | test | 23 (0) | 23 (0) | 18 (0) | 16 (0) | 1 (0) | 3 |
| 12 | Cycle (2) | first | test | 49 (1) | 49 (1) | 21 (0) | 25 (0) | 4 (0) | 1 |
|  |  | last | test | 29 (1) | 29 (1) | 26 (0) | 18 (0) | 67 (5) | 1 |
| 13 | Gather-scatter (2) | first | test | 41 (1) | 31 (0) | 33 (0) | 40 (1) | 4 (0) | 9 |
|  |  | last | test | 1 (0) | 1 (0) | 23 (0) | 15 (0) | 48 (5) | 9 |

- Found by at least three of five PNA models: both transactions in 6 attempts, only the last one in 4, only the first one in 1,
  neither in 2. No setting changes this.
- Seeing the attempt is neither needed nor enough: 7 of the 10 transactions without any laundering around them score 77 or more, while
  the last transaction of the cycle of 5 sees three and scores 23.
- All 26 are ACH payments, and ACH has the largest SHAP value of every one of them. It cannot separate the first from the last one.
- A single GNNExplainer weight is not reliable: two runs share about 30% of their five strongest neighbours. On average a direct
  neighbour of the same attempt has the weight 0.51, another direct neighbour 0.43; two steps away there is no difference (0.32, 0.34).

### No model finds laundering that is not ACH

Laundering transactions of validation and test, c2, five seeds. Recall at the threshold of each model, in percent; "highest score" is
the highest one any of the 20 models gives to a laundering transaction that is not ACH.

| Setting | ACH | GIN | GATv2 | Transformer | PNA | Not ACH | Found by any model | Highest score |
|---|---|---|---|---|---|---|---|---|
| Inductive | 1,923 | 46.9 | 42.0 | 53.3 | 58.2 | 302 | 0 | 38 |
| Transductive | 1,923 | 49.2 | 44.4 | 53.6 | 56.9 | 302 | 0 | 44 |
| + later days | 1,923 | 51.8 | 45.4 | 56.0 | 57.8 | 302 | 0 | 40 |
| Random transactions | 1,511 | 56.1 | 44.8 | 58.0 | 59.3 | 298 | 0 | 40 |
| Random attempts | 1,648 | 56.7 | 47.0 | 59.6 | 63.1 | 299 | 0 | 43 |
| Communities | 1,455 | 52.4 | 41.9 | 54.6 | 57.1 | 408 | 0 | 63 |

- None of the 120 models finds one of them. LightGBM on all 93 columns (temporal split, five seeds) finds 52% of the ACH ones and none
  of the other 302; its highest score for them is 3.7.
- In the temporal split they are 302 of 2,225 laundering transactions (14%), so the recall of these models cannot pass 86%. The GNNs were checked on c2 only.
- Two reasons are mixed: the payment format (86.6% of all laundering is ACH, 0.02% of the other payments are laundering), and the
  missing pattern (3,208 of the 3,209 transactions in attempts are ACH, so almost all the others belong to no attempt). These numbers cannot
  separate them.

### The shape of the attempts in HI-Small

Counted in `HI-Small_Patterns.txt`, attempts of two or more transactions. "Separate parts": the transactions of the attempt do
not connect all its accounts. "A to B, B to A": two transactions between the same two accounts.

| Typology | Attempts | In separate parts | No shared account at all | A to B, B to A |
|---|---|---|---|---|
| Fan-out | 40 | 0 | 0 | 0 |
| Fan-in | 36 | 0 | 0 | 0 |
| Gather-scatter | 51 | 0 | 0 | 4 |
| Scatter-gather | 44 | 0 | 0 | 11 |
| Cycle | 54 | 0 | 0 | 14 |
| Random | 28 | 0 | 0 | 0 |
| Bipartite | 31 | 31 | 31 | 0 |
| Stack | 43 | 26 | 0 | 12 |
| All | 327 | 57 | 31 | 41 |

- No two transactions of a bipartite attempt share an account, unlike the figure of Altman et al. Message passing along the attempt
  cannot connect them. Of the 27 stacks with more than two transactions, 26 are separate short chains.
- 41 attempts have the same shape under four names, so the typology of a very small attempt says nothing about its shape.

## Not in this file

- The GNN search (8 studies per dataset) and the final retrain of its winners: no results yet.
- Earlier LightGBM and MLP searches made with other methods (`outputs/superseded/`): replaced by section 1.
- Timing, memory and pilot runs (`outputs/side_tests/`): they measure speed, not model quality.
