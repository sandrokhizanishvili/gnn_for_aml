'''Explanations of test transactions: Shapley values for LightGBM (TreeSHAP), GNNExplainer edge weights for a GNN.'''
import copy

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from torch_geometric.explain import Explainer, GNNExplainer

from pipeline.gnn.model import device
from pipeline.gnn.train import make_loader

N_LICIT = 1000   # random licit test rows explained as the reference


def attempt_rows(data_dir, test):
    '''The test rows of the laundering attempts (2+ transactions) that start in the test window, as (edge_id,
    attempt, typology); and (edge_id, attempt) of every transaction of every attempt.'''
    later = torch.load(f'{data_dir}/later_days.pt', weights_only=False)
    attempts = pd.DataFrame(later['attempts'].numpy(), columns=['edge_id', 'attempt'])
    by_attempt = attempts.groupby('attempt')['edge_id']
    test_start, n_test = int(test.eval_mask.nonzero()[0]), len(test.eval_mask)
    rows = attempts[(by_attempt.transform('size') >= 2) & (by_attempt.transform('min') >= test_start) & (attempts['edge_id'] < n_test)]
    rows = rows.drop_duplicates('edge_id').sort_values('edge_id').reset_index(drop=True)
    rows['typology'] = np.array(later['typologies'])[rows['attempt']]
    assert bool(test.eval_mask[rows['edge_id'].to_numpy()].all()), 'only test transactions are explained'
    print(f"explained: {len(rows):,} test transactions of {rows['attempt'].nunique()} laundering attempts that start in the test window")
    return rows, attempts


def shap_lightgbm(model_file, X, y, test, rows, seed):
    '''Shapley values (log-odds) of a saved booster for the explained rows and N_LICIT random licit test rows.'''
    booster = lgb.Booster(model_file=model_file)
    test_rows = test.eval_mask.nonzero().squeeze(1).numpy()
    licit = np.sort(np.random.default_rng(seed).choice(test_rows[y[test_rows] == 0], N_LICIT, replace=False))
    edge_id = np.concatenate([rows['edge_id'].to_numpy(), licit])
    contrib, raw = booster.predict(X[edge_id], pred_contrib=True), booster.predict(X[edge_id], raw_score=True)
    assert np.allclose(contrib.sum(1), raw, atol=1e-6), 'the Shapley values and the base value must add up to the raw score'
    return {'edge_id': edge_id, 'attempt': np.concatenate([rows['attempt'].to_numpy(), np.full(N_LICIT, -1)]), 'y': y[edge_id],
            'prob': 1 / (1 + np.exp(-raw)), 'shap': contrib[:, :-1], 'base_value': contrib[0, -1], 'data': X[edge_id]}


def gnnexplainer(model, graph, labels, rows, attempts, mp_idx, readout_idx, r, seed):
    '''GNNExplainer on the sampled neighbourhood of every explained transaction -> one row per neighbour edge
    (weight, kind), one row per transaction.'''
    model.eval()
    model.mixed_precision = False   # 16-bit gradients can vanish without a gradient scaler
    n_before = int(graph.eval_mask.nonzero()[-1]) + 1   # the later days come after the last test row
    explained = copy.copy(graph)
    explained.eval_mask = torch.zeros_like(graph.eval_mask)
    explained.eval_mask[rows['edge_id'].to_numpy()] = True
    loader, seed_feats = make_loader(explained, False, mp_idx, readout_idx, dict(r, batch_size=1))
    explainer = Explainer(model=model, algorithm=GNNExplainer(epochs=100), explanation_type='phenomenon', edge_mask_type='object',
                          model_config=dict(mode='binary_classification', task_level='edge', return_type='raw'))
    weights, summary = [], []
    for batch in loader:
        batch = batch.to(device)
        row = rows.iloc[int(batch.input_id)]   # the seeds are the explained rows in edge order
        inputs = dict(edge_attr=batch.edge_attr, seed_index=batch.edge_label_index, seed_edge_feats=seed_feats[batch.input_id.cpu()])
        torch.manual_seed(seed)
        mask = explainer(batch.x, batch.edge_index, target=torch.ones(1, dtype=torch.long, device=device), index=0, **inputs).edge_mask
        with torch.no_grad():
            prob = float(torch.sigmoid(model(batch.x, batch.edge_index, **inputs)))
        table = pd.DataFrame({'transaction': row['edge_id'], 'edge_id': batch.e_id.cpu().numpy(), 'weight': mask.detach().cpu().numpy()})
        table = table[table['edge_id'] != row['edge_id']]   # its own edge
        same_attempt = table['edge_id'].isin(attempts['edge_id'][attempts['attempt'] == row['attempt']])
        table['kind'] = np.select([same_attempt, labels[table['edge_id'].to_numpy()] == 1], ['same attempt', 'other laundering'], 'licit')
        table['later_day'] = table['edge_id'] >= n_before
        weights.append(table)
        total = max(table['weight'].sum(), 1e-12)
        summary.append(dict(row, prob=prob, neighbours=len(table), same_attempt=int(same_attempt.sum()),
                            later_days=int(table['later_day'].sum()),
                            weight_share_same_attempt=table['weight'][same_attempt].sum() / total,
                            weight_share_later_days=table['weight'][table['later_day']].sum() / total))
    return pd.concat(weights), pd.DataFrame(summary)
