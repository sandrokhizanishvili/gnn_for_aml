'''Explanations of test transactions, library methods only: SHAP values per column of the LightGBM final (the shap
package, TreeSHAP), GNNExplainer weights of the neighbour transactions of a trained GNN (PyTorch Geometric).'''
import copy

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import torch
from torch_geometric.explain import Explainer, GNNExplainer

from pipeline.data import laundering_attempts
from pipeline.gnn.model import device
from pipeline.gnn.train import make_loader


def explained_rows(data_dir, test):
    '''The explained test rows, the same for every model: every test transaction of a laundering attempt of two or more
    transactions, with the typology and size of its attempt and its position in it (1 = first); and every transaction of
    every attempt.'''
    attempts = laundering_attempts(data_dir)
    by_attempt = attempts.groupby('attempt')['edge_id']
    attempts['position'], attempts['size'] = by_attempt.rank(method='first').astype(int), by_attempt.transform('size')
    test_rows = test.eval_mask.nonzero().squeeze(1).numpy()
    rows = attempts[(attempts['size'] >= 2) & attempts['edge_id'].isin(test_rows)].drop_duplicates('edge_id')
    print(f"explained: {len(rows):,} test transactions of {rows['attempt'].nunique():,} laundering attempts")
    return rows.sort_values('edge_id').reset_index(drop=True), attempts


def rows_by_class(test, seed):
    '''Every laundering test transaction and as many random licit ones: the transactions explained per class, the same
    for LightGBM and for a GNN.'''
    test_rows = test.eval_mask.nonzero().squeeze(1).numpy()
    label = test.y.numpy()[test_rows]
    licit = np.random.default_rng(seed).choice(test_rows[label == 0], int((label == 1).sum()), replace=False)
    return np.sort(np.concatenate([test_rows[label == 1], licit]))


def explain_lightgbm(model_file, X):
    '''The SHAP value of every column for every row of X, in log-odds: values + base value = the raw score of the row.'''
    explanation = shap.TreeExplainer(lgb.Booster(model_file=model_file))(X)
    return {'shap': explanation.values, 'base_value': explanation.base_values[0], 'data': X}


def explain_gnn(model, graph, labels, rows, attempts, mp_idx, readout_idx, r, seed):
    '''GNNExplainer on the sampled neighbourhood of every explained transaction, for the class in rows['target'] -> the rows
    with their score (logit), and one weight per neighbour edge with its kind (same attempt | other laundering | licit) and
    distance (1 or 2 steps).'''
    model.eval()
    model.mixed_precision = False   # 16-bit gradients can vanish without a gradient scaler
    explained = copy.copy(graph)
    explained.eval_mask = torch.zeros_like(graph.eval_mask)
    explained.eval_mask[rows['edge_id'].to_numpy()] = True
    loader, seed_feats = make_loader(explained, False, mp_idx, readout_idx, dict(r, batch_size=1))
    explainer = Explainer(model=model, algorithm=GNNExplainer(epochs=100), explanation_type='phenomenon', edge_mask_type='object',
                          model_config=dict(mode='binary_classification', task_level='edge', return_type='raw'))
    scores, weights = [], []
    for batch in loader:
        batch = batch.to(device)
        row, feats = rows.iloc[int(batch.input_id)], seed_feats[batch.input_id.cpu()]   # the seeds are the rows in edge order
        with torch.no_grad():
            scores.append(model(batch.x, batch.edge_index, batch.edge_attr, batch.edge_label_index, feats).item())
        torch.manual_seed(seed)
        mask = explainer(batch.x, batch.edge_index, target=torch.tensor([int(row['target'])], device=device), index=0, edge_attr=batch.edge_attr,
                         seed_index=batch.edge_label_index, seed_edge_feats=feats).edge_mask.detach().cpu().numpy()
        edge_id = batch.e_id.cpu().numpy()
        same = np.isin(edge_id, attempts['edge_id'][attempts['attempt'] == row['attempt']])
        one_step = torch.isin(batch.edge_index[1], batch.edge_label_index).cpu().numpy()
        table = pd.DataFrame({'transaction': row['edge_id'], 'edge_id': edge_id, 'weight': mask, 'steps': np.where(one_step, 1, 2),
                              'kind': np.select([same, labels[edge_id] == 1], ['same attempt', 'other laundering'], 'licit')})
        weights.append(table[edge_id != row['edge_id']])
    return rows.assign(score=scores), pd.concat(weights)
