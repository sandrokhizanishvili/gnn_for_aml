'''Explanations of test transactions: Shapley values of groups of inputs (LightGBM and GNN), exact Shapley values per
column (LightGBM), GNNExplainer weights and scores with the laundering attempt changed (GNN).'''
import copy

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.explain import Explainer, GNNExplainer

from pipeline.data import laundering_attempts
from pipeline.gnn.model import device
from pipeline.gnn.train import make_loader

N_LICIT = 1000   # random licit test rows: explained, and the source of the neutral values
N_DRAWS = 20     # random orders (and neutral values) per explained transaction

# Part of a column name -> its group. The first match counts.
COLUMN_GROUPS = {'_bins_': 'GFP pattern counts', '_ts_': 'GFP time statistics', '_amt_': 'GFP amount statistics',
                 'source_': 'GFP fan and degree', 'dest_': 'GFP fan and degree',
                 'Amount': 'amount', 'Struct_Band': 'amount', 'Hour': 'time of day and week', 'DayOfWeek': 'time of day and week',
                 'Is_Weekend': 'time of day and week', 'Dt_': 'time since last transaction', 'PayFmt': 'payment format',
                 'Bank_Risk': 'bank risk', 'Same_Bank': 'same bank, self-loop', 'Is_Self_Loop': 'same bank, self-loop'}
GROUPS = list(dict.fromkeys(COLUMN_GROUPS.values())) + ['account types', 'neighbour links', 'neighbour features']
TYPES, LINKS, NEIGHBOURS = (GROUPS.index(g) for g in ('account types', 'neighbour links', 'neighbour features'))


def group_of_columns(columns):
    '''The position in GROUPS of each edge column.'''
    return np.array([GROUPS.index(next(g for part, g in COLUMN_GROUPS.items() if part in c)) for c in columns])


def explained_rows(data_dir, test, seed):
    '''The explained test rows with their kind: attempt (2+ transactions; with its typology, size and the position of the
    transaction in it, 1 = first) | other laundering | licit (N_LICIT random ones); and every transaction of every attempt.'''
    attempts = laundering_attempts(data_dir)
    by_attempt = attempts.groupby('attempt')['edge_id']
    attempts['position'], attempts['size'] = by_attempt.rank(method='first').astype(int), by_attempt.transform('size')
    test_rows = test.eval_mask.nonzero().squeeze(1).numpy()
    y = test.y[test.eval_mask].numpy()
    in_attempt = attempts[attempts['size'] >= 2].drop_duplicates('edge_id')
    licit = np.random.default_rng(seed).choice(test_rows[y == 0], N_LICIT, replace=False)
    rows = pd.DataFrame({'edge_id': np.concatenate([test_rows[y == 1], licit])}).merge(in_attempt, how='left', on='edge_id')
    rows['kind'] = np.where(rows['edge_id'].isin(licit), 'licit', np.where(rows['attempt'].notna(), 'attempt', 'other laundering'))
    print(rows['kind'].value_counts().to_string())
    return rows.sort_values('edge_id').reset_index(drop=True), attempts


def group_shapley(score, rng):
    '''Shapley values of GROUPS for one transaction: the groups are added one by one in N_DRAWS random orders.
    score(present, draw) = the logit of each row of present (groups kept; the others take the neutral values of the draw).'''
    values, neutral, n = np.zeros(len(GROUPS)), 0.0, len(GROUPS)
    for draw in range(N_DRAWS):
        position = rng.permutation(n)   # position[g] = when group g is added
        logits = score(position < np.arange(n + 1)[:, None], draw)
        values += np.diff(logits)[position] / N_DRAWS
        neutral += logits[0] / N_DRAWS
    return dict(zip(GROUPS, values), neutral_score=neutral, score=logits[-1])


# ---------------------------------------------------------------- LightGBM

def explain_lightgbm(model_file, X, rows, columns, used, seed):
    '''Shapley values of a saved booster: per group (a table like explain_gnn) and exact ones per column (TreeSHAP).
    used = the columns of X the booster was trained on.'''
    booster = lgb.Booster(model_file=model_file)
    group = np.concatenate([group_of_columns(columns), np.full(X.shape[1] - len(columns), TYPES)])
    licit = rows['edge_id'][rows['kind'] == 'licit'].to_numpy()
    table = []
    for e in rows['edge_id']:
        rng = np.random.default_rng([seed, e])
        neutral = X[rng.choice(licit, N_DRAWS)]

        def score(present, draw):
            return booster.predict(np.where(present[:, group], X[e], neutral[draw])[:, used], raw_score=True)
        table.append(group_shapley(score, rng))
    data = X[rows['edge_id'].to_numpy()][:, used]
    exact = booster.predict(data, pred_contrib=True)
    return pd.concat([rows, pd.DataFrame(table)], axis=1), {'shap': exact[:, :-1], 'base_value': exact[0, -1], 'data': data}


# ---------------------------------------------------------------- GNN

def score_versions(model, batch, x, edge_attr, seed_feats, keep):
    '''The logits of several versions of one sampled neighbourhood, scored as one batch. x, edge_attr and seed_feats hold
    one entry per version; keep [versions, edges] = the edges left in.'''
    shift = torch.arange(len(x), device=device) * x.shape[1]
    edge_index = batch.edge_index[:, None] + shift[:, None]
    with torch.no_grad():
        return model(x.flatten(0, 1), edge_index[:, keep], edge_attr[keep], batch.edge_label_index + shift, seed_feats).cpu().numpy()


def shapley_gnn(model, batch, own, own_edge, edge_attr, licit_attr, licit_types, mp_idx, readout_idx, group, rng):
    '''group_shapley of one transaction. own = its edge columns; own_edge marks it among the sampled edges; edge_attr =
    the columns of the sampled edges; licit_attr, licit_types = the columns and account types of the licit rows.'''
    n_edges, ends = len(edge_attr), batch.edge_label_index[:, 0]
    other = torch.ones(len(batch.x), dtype=torch.bool, device=device)
    other[ends] = False
    neutral = torch.from_numpy(rng.integers(len(licit_attr), size=N_DRAWS))
    neutral_edges = torch.from_numpy(rng.integers(len(licit_attr), size=(N_DRAWS, n_edges)))
    neutral_nodes = torch.from_numpy(rng.integers(len(licit_attr), size=(N_DRAWS, len(batch.x))))

    def score(present, draw):
        present = torch.from_numpy(present).to(device)
        feats = torch.where(present[:, group], own, licit_attr[neutral[draw]])
        attr = torch.where(present[:, NEIGHBOURS, None, None], edge_attr, licit_attr[neutral_edges[draw]])
        attr[:, own_edge] = feats[:, None]
        x = torch.where(present[:, NEIGHBOURS, None, None] | ~other[:, None], batch.x, licit_types[0, neutral_nodes[draw]])
        x[:, ends] = torch.where(present[:, TYPES, None, None], batch.x[ends], licit_types[:, neutral[draw]])
        return score_versions(model, batch, x, attr[:, :, mp_idx], feats[:, readout_idx], present[:, LINKS, None] | own_edge)
    return group_shapley(score, rng)


def change_edges(model, batch, edge_attr, seed_feats, changed, licit_attr, mp_idx, rng):
    '''The logit with the features of the changed edges made neutral, and with these edges removed.'''
    neutral_edges = torch.from_numpy(rng.integers(len(licit_attr), size=(N_DRAWS, len(edge_attr))))
    attr = torch.where(changed[:, None], licit_attr[neutral_edges], edge_attr)[:, :, mp_idx]
    x = batch.x.expand(N_DRAWS, -1, -1)
    keep = torch.ones(N_DRAWS, len(edge_attr), dtype=torch.bool, device=device)
    neutral = score_versions(model, batch, x, attr, seed_feats.expand(N_DRAWS, -1), keep).mean()
    removed = score_versions(model, batch, x[:1], attr[:1], seed_feats, ~changed[None])[0]
    return neutral, removed


def control_edges(same_attempt, licit, ach, one_step, rng):
    '''As many random licit edges as the attempt has, at the same distance (one step or two), ACH ones first; None when there
    are too few.'''
    control = np.zeros(len(same_attempt), dtype=bool)
    for distance in (one_step, ~one_step):
        needed, available = int((same_attempt & distance).sum()), rng.permutation(np.flatnonzero(licit & distance))
        if needed > len(available):
            return None
        control[available[np.argsort(~ach[available], kind='stable')][:needed]] = True
    return control


def explain_gnn(model, graph, labels, rows, attempts, columns, mp_idx, readout_idx, r, seed):
    '''Every explained transaction on its sampled neighbourhood -> three tables: Shapley values per group; for the attempt
    transactions, GNNExplainer's ROC-AUC and the scores with the attempt changed; the GNNExplainer weight of every edge.'''
    model.eval()
    model.mixed_precision = False   # 16-bit gradients can vanish without a gradient scaler
    explained = copy.copy(graph)
    explained.eval_mask = torch.zeros_like(graph.eval_mask)
    explained.eval_mask[rows['edge_id'].to_numpy()] = True
    loader, seed_feats = make_loader(explained, False, mp_idx, readout_idx, dict(r, batch_size=1))
    explainer = Explainer(model=model, algorithm=GNNExplainer(epochs=100), explanation_type='phenomenon', edge_mask_type='object',
                          model_config=dict(mode='binary_classification', task_level='edge', return_type='raw'))
    licit = rows['edge_id'][rows['kind'] == 'licit'].to_numpy()
    licit_attr, licit_types = graph.edge_attr[licit].to(device), graph.x[graph.edge_index[:, licit]].to(device)
    group = torch.from_numpy(group_of_columns(columns)).to(device)
    shapley, changed, weights = [], [], []
    for batch in loader:
        batch = batch.to(device)
        row, feats = rows.iloc[int(batch.input_id)], seed_feats[batch.input_id.cpu()]   # the seeds are the rows in edge order
        rng, edge_id = np.random.default_rng([seed, row['edge_id']]), batch.e_id.cpu()
        attr, own_edge = graph.edge_attr[edge_id].to(device), batch.e_id == row['edge_id']
        shapley.append(shapley_gnn(model, batch, graph.edge_attr[row['edge_id']].to(device), own_edge, attr, licit_attr,
                                   licit_types, mp_idx, readout_idx, group, rng))
        if row['kind'] != 'attempt':
            continue
        torch.manual_seed(seed)
        mask = explainer(batch.x, batch.edge_index, target=torch.ones(1, dtype=torch.long, device=device), index=0, edge_attr=batch.edge_attr,
                         seed_index=batch.edge_label_index, seed_edge_feats=feats).edge_mask.detach().cpu().numpy()
        edge_id, neighbour = edge_id.numpy(), ~own_edge.cpu().numpy()
        same = np.isin(edge_id, attempts['edge_id'][attempts['attempt'] == row['attempt']]) & neighbour
        licit_edge = (labels[edge_id] == 0) & neighbour
        other = neighbour & ~same & ~licit_edge   # laundering of other attempts, or of none
        one_step = torch.isin(batch.edge_index[1], batch.edge_label_index).cpu().numpy()
        result = {**row[['edge_id', 'attempt', 'typology', 'position', 'size']], 'neighbours': int(neighbour.sum()),
                  'same_attempt': int(same.sum()), 'same_attempt_earlier': int((same & (edge_id < row['edge_id'])).sum()), 'as_it_is': shapley[-1]['score']}
        for name, a, b in (('attempt_licit', same, licit_edge), ('other_licit', other, licit_edge), ('attempt_other', same, other)):
            a, b = mask[a & one_step], mask[b & one_step]   # one distance only: closer edges get higher weights
            both = len(a) and len(b)
            result[f'roc_auc_{name}'] = roc_auc_score(np.repeat([1, 0], [len(a), len(b)]), np.concatenate([a, b])) if both else np.nan
        if same.any():
            ach = (attr[:, columns.index('PayFmt_ACH')] == 1).cpu().numpy()
            control = control_edges(same, licit_edge, ach, one_step, rng)
            result['control_ach'] = np.nan if control is None else ach[control].mean()
            for name, edges in (('attempt', same), ('control', control)):
                if edges is not None:
                    result[f'{name}_neutral'], result[f'{name}_removed'] = change_edges(
                        model, batch, attr, feats, torch.from_numpy(edges).to(device), licit_attr, mp_idx, rng)
        changed.append(result)
        kind = np.select([same, other], ['same attempt', 'other laundering'], 'licit')
        weights.append(pd.DataFrame({'transaction': row['edge_id'], 'edge_id': edge_id, 'weight': mask, 'kind': kind,
                                     'steps': np.where(one_step, 1, 2)})[neighbour])
    return pd.concat([rows, pd.DataFrame(shapley)], axis=1), pd.DataFrame(changed), pd.concat(weights)
