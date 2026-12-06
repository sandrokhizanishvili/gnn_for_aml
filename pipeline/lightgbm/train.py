'''LightGBM fits: the fixed values on the train rows (mode train), and the final refit of the frozen configuration on
the train + val rows for the frozen number of rounds.'''
import time

import numpy as np
from sklearn.metrics import average_precision_score

from pipeline.data import SPLITS, transaction_weight
from pipeline.lightgbm.model import LOSS_WEIGHT, fit_booster, predict_booster
from pipeline.metrics import best_f1_threshold, compute_metrics, epoch_row, per_transaction


def fit_fixed_booster(hp, X, y, rows, tx, seed):
    '''Mode train: hp['params'] on the train rows; the round with the best validation PR-AUC (every check_every
    rounds) and its best-F1 threshold; every split scored once. rows = the scored rows of each split. tx = the
    transaction of every row (Elliptic++): a transaction is scored once and counts once in the fit; None = a row is
    a transaction. Returns (booster, best round, threshold, {split: metrics}, {split: {edge_id, y, prob}}).'''
    weight = None if tx is None else transaction_weight(tx[rows['train']])
    booster = fit_booster(hp['params'], hp['settings'], X[rows['train']], y[rows['train']], hp['rounds'], seed, weight=weight)

    def score(split, k):
        prob, positions = predict_booster(booster, X[rows[split]], k), np.arange(len(rows[split]))
        if tx is None:
            return y[rows[split]], prob, positions
        return per_transaction(y[rows[split]], prob, positions, tx[rows[split]])

    val_pr_auc = {k: average_precision_score(*score('val', k)[:2]) for k in range(hp['check_every'], hp['rounds'] + 1, hp['check_every'])}
    best_round = max(val_pr_auc, key=val_pr_auc.get)
    threshold, _ = best_f1_threshold(*score('val', best_round)[:2])
    metrics, preds = {}, {}
    for split in SPLITS:
        labels, prob, positions = score(split, best_round)
        metrics[split] = compute_metrics(labels, prob, threshold)
        preds[split] = {'edge_id': rows[split][positions], 'y': labels, 'prob': prob}
    return booster, best_round, threshold, metrics, preds


def fit_final_booster(params, hp, X, y, rows, rounds, seed):
    '''Train and val are scored every hp['check_every'] rounds for history.csv only (val is training data here).
    Returns (booster, history).'''
    fit_rows = slice(rows['train'].start, rows['val'].stop)
    X_train, y_train, X_val, y_val = X[rows['train']], y[rows['train']], X[rows['val']], y[rows['val']]
    marks = set(range(hp['check_every'], rounds, hp['check_every'])) | {rounds}
    history, last_time = [], time.time()

    def checkpoint(env):
        nonlocal last_time
        k = env.iteration + 1
        if k in marks:
            row = epoch_row(k, y_train, predict_booster(env.model, X_train, k), y_val, predict_booster(env.model, X_val, k),
                            LOSS_WEIGHT, last_time)
            print(f"round {k:4d} | loss {row['train_loss']:.4f} / {row['val_loss']:.4f} | F1 {row['train_f1']:.4f} / "
                  f"{row['val_f1']:.4f} @ {row['threshold']:.3f} | PR-AUC {row['train_pr_auc']:.4f} / {row['val_pr_auc']:.4f}", flush=True)
            history.append(row)
            last_time = time.time()

    booster = fit_booster(params, hp['settings'], X[fit_rows], y[fit_rows], rounds, seed, callbacks=[checkpoint])
    return booster, history
