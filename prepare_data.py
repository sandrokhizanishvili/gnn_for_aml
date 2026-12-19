'''Data preparation: the raw IBM HI-Small files in data/raw -> every input of run.py (conf/prepare_data.yaml).

    python prepare_data.py                    graphs (features, split, the three snapshots) -> rwpe -> gfp_tuned
    python prepare_data.py step=rwpe          one step; each step skips files that already exist
    python prepare_data.py dataset=elliptic   the Elliptic++ graphs, from its raw files in data/elliptic/raw
    python prepare_data.py step=later_days    the transactions after the cutoff, for mode rescore / explain of run.py
    python prepare_data.py step=communities   the communities of accounts, for split=communities of run.py
    python prepare_data.py dataset=elliptic step=later_days   the same two steps for Elliptic++ (time steps 43-49; wallets)

Writes under paths.data: train/val/test_graph.pt, feature_meta.json, rwpe/rwpe_k<k>_<split>.pt,
gfp_variants/tuned.npy + tuned_cols.json, later_days.pt, communities.pt. Same operations and order as the thesis
notebooks, so the files come out identical.'''
import json
import os
import subprocess

import hydra
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from omegaconf import OmegaConf
from torch_geometric.data import Data

from pipeline.gfp import normalise_gfp_sheet, stream

RAW_COLS = ['Timestamp', 'src_bank', 'src_account', 'dst_bank', 'dst_account', 'Amount Received', 'Receiving Currency',
            'Amount Paid', 'Payment Currency', 'Payment Format', 'label']
SPLITS = ('train', 'val', 'test')
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- raw file, edge and node features

def load_raw(cfg, all_days=False):
    '''Transactions before the cutoff, time-sorted, with Amount_USD; the account -> node index map (first appearance).
    all_days: the later transactions too, their new accounts numbered last.'''
    edges = pd.read_csv(f"{cfg['raw']}/HI-Small_Trans.csv", names=RAW_COLS, header=0, low_memory=False)
    edges['Timestamp'] = pd.to_datetime(edges['Timestamp'])
    if not all_days:
        edges = edges[edges['Timestamp'] < cfg['cutoff']]
    edges = edges.sort_values('Timestamp', kind='stable').reset_index(drop=True)
    fx = pd.read_csv(os.path.join(HERE, cfg['fx_rates']), float_precision='round_trip')   # the default parser is 1 bit off
    fx = fx.set_index(['currency', 'date'])['rate']
    key = pd.MultiIndex.from_arrays([edges['Payment Currency'], edges['Timestamp'].dt.strftime('%Y-%m-%d')])
    rate = fx.reindex(key)
    assert rate.notna().all(), f"{cfg['fx_rates']} has no rate for a (currency, date) of the transactions"
    edges['Amount_USD'] = edges['Amount Paid'] * rate.to_numpy()
    edges = edges.drop(columns=['Amount Received', 'Receiving Currency', 'Amount Paid', 'Payment Currency'])
    before = edges['Timestamp'] < cfg['cutoff']
    accounts = pd.concat([edges[col][rows] for rows in (before, ~before) for col in ('src_account', 'dst_account')])
    account_to_idx = {a: i for i, a in enumerate(accounts.unique())}
    print(f"{len(edges):,} transactions ({int(before.sum()):,} before {cfg['cutoff']}) | laundering {int(edges['label'].sum()):,} | accounts {len(account_to_idx):,}")
    return edges, account_to_idx


def baseline_features(edges, t1, m):
    '''The 20 baseline edge columns: amount, structuring band, time encodings, flags, time since the account's previous
    transaction, bank risk (train-label target encoding, causal on the train rows).'''
    f = pd.DataFrame(index=edges.index)
    f['Amount_Log'] = np.log1p(edges['Amount_USD'])
    f['Struct_Band'] = edges['Amount_USD'].between(9000, 10000).astype(np.int8)
    hour, dow = edges['Timestamp'].dt.hour, edges['Timestamp'].dt.dayofweek
    f['Hour_Sin'], f['Hour_Cos'] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f['DayOfWeek_Sin'], f['DayOfWeek_Cos'] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    f['Is_Weekend'] = (dow >= 5).astype(np.int8)
    f['Is_Self_Loop'] = (edges['src_account'] == edges['dst_account']).astype(np.int8)
    f['Same_Bank'] = (edges['src_bank'] == edges['dst_bank']).astype(np.int8)
    seconds, ten_days = edges['Timestamp'].astype('int64') // 10**9, 10 * 24 * 3600
    f['Dt_Src_Log'] = np.log1p((seconds - seconds.groupby(edges['src_account']).shift()).fillna(ten_days))
    f['Dt_Dst_Log'] = np.log1p((seconds - seconds.groupby(edges['dst_account']).shift()).fillna(ten_days))
    is_train, label = np.arange(len(edges)) < t1, edges['label']
    prior = label[is_train].mean()
    for col, bank_col in (('Src_Bank_Risk', 'src_bank'), ('Dst_Bank_Risk', 'dst_bank')):
        bank = edges[bank_col]
        causal = (label.groupby(bank).cumsum() - label + m * prior) / (label.groupby(bank).cumcount() + m)   # strictly earlier rows
        stats = edges[is_train].groupby(bank_col)['label'].agg(['sum', 'count'])
        frozen = bank.map((stats['sum'] + m * prior) / (stats['count'] + m)).fillna(prior)                   # the train window, frozen
        f[col] = np.where(is_train, causal, frozen).astype(np.float32)
    fmt = pd.get_dummies(edges['Payment Format'], prefix='PayFmt').astype(np.int8)
    return pd.concat([f, fmt], axis=1)


def node_features(cfg, account_to_idx):
    '''One row per node (account_to_idx order): the one-hot of the entity type ("Corporation #33520" -> Corporation).'''
    accounts = pd.read_csv(f"{cfg['raw']}/HI-Small_accounts.csv", low_memory=False).drop_duplicates('Account Number')
    onehot = pd.get_dummies(accounts['Entity Name'].str.extract(r'^([A-Za-z]+)', expand=False), prefix='EntityType').astype(np.int8)
    onehot.index = accounts['Account Number']
    x = onehot.reindex(account_to_idx.keys()).fillna(0).to_numpy(dtype=np.float32)   # accounts missing from the file -> 0
    return torch.tensor(x), list(onehot.columns)


def load_elliptic(cfg, all_steps=False):
    '''Elliptic++: one edge per (input wallet, output wallet) pair of a transaction, sorted by time step. An edge takes
    the label and the columns of its transaction and an equal share of its total_BTC.
    Returns the edges, the baseline columns and the rows where train and validation end.
    all_steps: the steps after last_step too, their new wallets numbered last.'''
    e, raw = cfg['elliptic'], cfg['raw']
    tx = pd.read_csv(f'{raw}/txs_features.csv', usecols=['txId', 'Time step'] + e['baseline']).merge(pd.read_csv(f'{raw}/txs_classes.csv'))
    edges = pd.read_csv(f'{raw}/AddrTx_edgelist.csv').merge(pd.read_csv(f'{raw}/TxAddr_edgelist.csv'), on='txId').merge(tx, on='txId')
    if not all_steps:
        edges = edges[edges['Time step'] <= e['last_step']]
    edges = edges.sort_values('Time step', kind='stable').reset_index(drop=True)
    before = edges['Time step'] <= e['last_step']
    wallets = pd.concat([edges[col][rows] for rows in (before, ~before) for col in ('input_address', 'output_address')]).unique()
    node = pd.Series(range(len(wallets)), index=wallets)   # index by first appearance
    edges['src'], edges['dst'] = (node[edges[col]].to_numpy() for col in ('input_address', 'output_address'))
    edges['label'] = edges['class'].map({1: 1, 2: 0, 3: -1})   # illicit, licit, unknown
    edges['Amount'] = edges['total_BTC'] / edges.groupby('txId')['txId'].transform('size')
    base = np.log1p(edges[['Amount'] + e['baseline']]).add_suffix('_Log')
    t1, t2 = (int(t) for t in np.searchsorted(edges['Time step'], e['split_steps'], side='right'))
    print(f"{len(edges):,} edges | transactions {edges['txId'].nunique():,} | illicit edges {int((edges['label'] == 1).sum()):,} | wallets {len(wallets):,}")
    return edges, base, t1, t2


# ---------------------------------------------------------------- GFP

def gfp_colnames(p):
    '''The column names snapml emits for a parameter set, in its order (pattern histograms, then vertex statistics).'''
    names, cols = ['fan', 'deg', 'ratio', 'avg', 'sum', 'min', 'max', 'median', 'var', 'skew', 'kurtosis'], []
    for pattern in ('fan', 'degree', 'scatter-gather', 'temp-cycle', 'lc-cycle'):
        if p[pattern]:
            bins = p[f'{pattern}_bins']
            ranges = [f'{lo}-{hi}' for lo, hi in zip(bins, bins[1:])] + [f'{bins[-1]}-inf']
            sides = ['in', 'out'] if pattern in ('fan', 'degree') else [None]
            cols += [f'{pattern}_{s}_bins_{r}' if s else f'{pattern}_bins_{r}' for s in sides for r in ranges]
    for who in ('source', 'dest'):
        for direction in ('out', 'in'):
            cols += [f'{who}_{names[k]}_{direction}' for k in p['vertex_stats_feats'] if k <= 2]
            for label in ({3: 'ts', 4: 'amt'}[c] for c in p['vertex_stats_cols']):
                cols += [f'{who}_{names[k]}_{label}_{direction}' for k in p['vertex_stats_feats'] if k >= 3]
    return cols


def node_ids_and_seconds(edges, account_to_idx):
    '''HI-Small: the node index of the two accounts and the unix seconds of every transaction.'''
    src, dst = (edges[c].map(account_to_idx).to_numpy() for c in ('src_account', 'dst_account'))
    return src, dst, edges['Timestamp'].astype('int64').to_numpy() // 10**9


def run_gfp(cfg, src, dst, seconds, amount, params, batch, work_dir):
    '''snapml GFP over every edge, streamed in batches -> float32 [n, features] (the 5 input columns dropped).'''
    X = np.column_stack([np.arange(len(src)), src, dst, seconds - seconds.min(), amount]).astype(np.float64)
    if not cfg['gfp']['python']:
        return stream(X, params, batch)[:, 5:]
    paths = [os.path.abspath(f'{work_dir}/_gfp_{name}') for name in ('input.npy', 'params.json', 'output.npy')]
    np.save(paths[0], X)
    json.dump(params, open(paths[1], 'w'))
    script = os.path.join(HERE, 'pipeline', 'gfp.py')
    wsl = cfg['gfp']['python'].startswith('wsl')
    args = [('/mnt/' + p[0].lower() + p[2:].replace('\\', '/')) if wsl else p for p in [script] + paths]
    print(f"gfp: {len(X):,} edges in batches of {batch} through {cfg['gfp']['python']} ...", flush=True)
    subprocess.run(cfg['gfp']['python'].split() + args + [str(batch)], check=True)
    out = np.load(paths[2])[:, 5:]
    for p in paths:
        os.remove(p)
    return out


# ---------------------------------------------------------------- the three steps

def edge_features(cfg, out, later=False):
    '''The edges of either dataset with their features (later: the edges after the cutoff too). Returns the edges, the
    node rows and their column names, edge_index, edge_time, the edge columns (baseline, then GFP), the number of
    baseline columns and the rows where train and validation end.'''
    elliptic = cfg['dataset']['name'] == 'elliptic'
    if elliptic:
        edges, base, t1, t2 = load_elliptic(cfg, later)
        src, dst, edge_time, amount = (edges[c].to_numpy() for c in ('src', 'dst', 'Time step', 'Amount'))
        seconds = (edge_time - 1) * cfg['elliptic']['step_seconds']
        x, node_cols = torch.ones(int(max(src.max(), dst.max())) + 1, 1), ['Constant']   # no node features: a placeholder of ones
        params, batch = dict(cfg['gfp']['default'], **cfg['elliptic']['gfp']), cfg['elliptic']['gfp_batch']
    else:
        edges, account_to_idx = load_raw(cfg, later)
        t1, t2 = (int((edges['Timestamp'] < cfg['cutoff']).sum() * f) for f in cfg['split'])
        base = baseline_features(edges, t1, cfg['bank_risk_m'])
        src, dst, seconds = node_ids_and_seconds(edges, account_to_idx)
        edge_time, amount = seconds, edges['Amount_USD'].to_numpy()
        x, node_cols = node_features(cfg, account_to_idx)
        params, batch = cfg['gfp']['default'], cfg['gfp']['batch']
    gfp_cols = gfp_colnames(params)
    gfp = pd.DataFrame(run_gfp(cfg, src, dst, seconds, amount, params, batch, out), columns=gfp_cols)
    if not elliptic:   # causality: a first transaction sees at most its batch
        first = (edges.groupby('src_account').cumcount() == 0).to_numpy()
        assert gfp.loc[first, 'source_deg_out'].max() < batch, 'degrees beyond one batch: future leakage'
    feats = pd.concat([base, gfp], axis=1).fillna(0).astype(np.float32)
    feats[gfp_cols] = normalise_gfp_sheet(feats[gfp_cols].to_numpy(), gfp_cols, t1)   # fit on the train rows only
    return edges, x, node_cols, torch.tensor(np.stack([src, dst])), torch.tensor(edge_time), feats, len(base.columns), t1, t2


def step_graphs(cfg, out):
    '''Features, the temporal split and the three cumulative snapshots.'''
    elliptic = cfg['dataset']['name'] == 'elliptic'
    edges, x, node_cols, edge_index, edge_time, feats, n_base, t1, t2 = edge_features(cfg, out)
    edge_attr, labels = torch.tensor(feats.to_numpy(dtype=np.float32)), edges['label'].to_numpy()
    for split, n_rows, eval_start in (('train', t1, 0), ('val', t2, t1), ('test', len(edges), t2)):
        eval_mask = (np.arange(n_rows) >= eval_start) & (labels[:n_rows] >= 0)   # Elliptic++: unknown edges are -1
        # .clone(): a view would make torch.save write the whole array into every snapshot file
        graph = Data(x=x, edge_index=edge_index[:, :n_rows].clone(), edge_attr=edge_attr[:n_rows].clone(),
                     edge_time=edge_time[:n_rows].clone(), y=torch.tensor(np.where(eval_mask, labels[:n_rows], -1)),
                     eval_mask=torch.tensor(eval_mask), num_nodes=len(x))
        if elliptic:   # scores and the loss are per transaction
            graph.tx_id = torch.tensor(edges['txId'].to_numpy()[:n_rows])
        torch.save(graph, f'{out}/{split}_graph.pt')
        print(f'{split:<5} edges={n_rows:>9,} evaluated={int(eval_mask.sum()):>9,} laundering={int((graph.y == 1).sum()):,}')
    base_cols, gfp_cols = list(feats.columns[:n_base]), list(feats.columns[n_base:])
    meta = {'split_steps': cfg['elliptic']['split_steps']} if elliptic else \
        {'truncation': f"kept Timestamp < {cfg['cutoff']}", 'bank_risk_smoothing_m': cfg['bank_risk_m']}
    json.dump({'BASE_EDGE_COLS': base_cols, 'GFP_FEAT_COLS': gfp_cols, 'EDGE_FEAT_COLS': base_cols + gfp_cols,
               'NODE_FEAT_COLS': node_cols, 'EDGE_DIM': len(base_cols) + len(gfp_cols), 'NODE_DIM': len(node_cols),
               **meta, 'split_rows': {'train': t1, 'val': t2, 'test': len(edges)}}, open(f'{out}/feature_meta.json', 'w'), indent=2)


def rwpe(src, dst, num_nodes, k_max):
    '''Random-walk encoding: RWPE(v)[k-1] = P^k[v, v] with P = D_out^-1 A from the edges without self-loops.'''
    keep = src != dst
    src, dst = src[keep], dst[keep]
    adjacency = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(num_nodes, num_nodes))
    adjacency.sum_duplicates()
    inv_degree = (1.0 / np.maximum(np.bincount(src, minlength=num_nodes), 1)).astype(np.float32)
    transition = (sp.diags(inv_degree) @ adjacency).tocsr().astype(np.float32)
    out, power = np.zeros((num_nodes, k_max), dtype=np.float32), transition.copy()
    out[:, 0] = power.diagonal()
    for k in range(2, k_max + 1):
        power = (power @ transition).tocsr()
        out[:, k - 1] = power.diagonal()
        print(f'  step {k:>2} | nnz(P^{k}) = {power.nnz:,}', flush=True)
    return out


def step_rwpe(cfg, out):
    '''One encoding file per (k, split) from the snapshot's own edges.'''
    os.makedirs(f'{out}/rwpe', exist_ok=True)
    graph = torch.load(f'{out}/test_graph.pt', weights_only=False)   # every snapshot is a prefix of the test edges
    n_rows = json.load(open(f'{out}/feature_meta.json'))['split_rows']
    src, dst = graph.edge_index.numpy()
    for k in cfg['rwpe']['k']:
        for split in SPLITS:
            path = f'{out}/rwpe/rwpe_k{k}_{split}.pt'
            if os.path.exists(path):
                continue
            print(f'rwpe k={k} {split}: {n_rows[split]:,} edges')
            enc = rwpe(src[:n_rows[split]], dst[:n_rows[split]], graph.num_nodes, k)
            assert not np.isnan(enc).any() and enc.min() >= 0 and enc.max() <= 1
            torch.save(torch.from_numpy(enc), path)


def step_gfp_tuned(cfg, out):
    '''The 64-column GFP sheet with the longer windows, raw (run.py normalises it on the train rows at load time).'''
    os.makedirs(f'{out}/gfp_variants', exist_ok=True)
    edges, account_to_idx = load_raw(cfg)
    # The thesis built this sheet from the saved feature file, so its amounts had been through float32 and CSV text:
    # the same round trip here keeps the sheet identical (it moves large amounts by up to ~1e-6 relative).
    edges['Amount_USD'] = np.expm1(np.log1p(edges['Amount_USD'].to_numpy()).astype(np.float32).astype(str).astype(np.float64))
    params = dict(cfg['gfp']['default'], **cfg['gfp']['tuned'])
    cols = gfp_colnames(params)
    inputs = *node_ids_and_seconds(edges, account_to_idx), edges['Amount_USD'].to_numpy()
    sheet = np.ascontiguousarray(run_gfp(cfg, *inputs, params, cfg['gfp']['batch'], out), dtype=np.float32)
    assert sheet.shape == (len(edges), len(cols)) and not np.isnan(sheet).any()
    np.save(f'{out}/gfp_variants/tuned.npy', sheet)
    json.dump(cols, open(f'{out}/gfp_variants/tuned_cols.json', 'w'), indent=1)
    print(f'tuned sheet {sheet.shape} -> {out}/gfp_variants/')


def step_later_days(cfg, out):
    '''The edges after the cutoff with the features of step_graphs and their new nodes -> later_days.pt. HI-Small: also
    the laundering attempts of the patterns file. The rows before the cutoff must come out as in test_graph.pt.'''
    elliptic = cfg['dataset']['name'] == 'elliptic'
    old, meta = torch.load(f'{out}/test_graph.pt', weights_only=False), json.load(open(f'{out}/feature_meta.json'))
    n_old = meta['split_rows']['test']
    edges, x, _, edge_index, edge_time, feats, n_base, _, _ = edge_features(cfg, out, later=True)
    edge_attr = torch.tensor(feats.to_numpy(dtype=np.float32))
    # HI-Small: the last rows before the cutoff share their GFP batch with the first later rows
    whole = n_old if elliptic else n_old - n_old % cfg['gfp']['batch']
    assert list(feats.columns) == meta['EDGE_FEAT_COLS'] and torch.equal(x[:old.num_nodes], old.x) \
        and torch.equal(edge_index[:, :n_old], old.edge_index) and torch.equal(edge_time[:n_old], old.edge_time) \
        and torch.equal(edge_attr[:n_old, :n_base], old.edge_attr[:, :n_base]) \
        and torch.equal(edge_attr[:whole], old.edge_attr[:whole]), 'the rows before the cutoff differ from test_graph.pt'
    later = slice(n_old, len(edges))
    saved = {'x': x[old.num_nodes:].clone(), 'edge_index': edge_index[:, later].clone(), 'edge_attr': edge_attr[later].clone(),
             'edge_time': edge_time[later].clone(), 'label': torch.tensor(edges['label'].to_numpy()[later])}
    if elliptic:
        saved['tx_id'] = torch.tensor(edges['txId'].to_numpy()[later])
    else:
        saved['attempts'], saved['typologies'] = pattern_attempts(cfg, edges)
    torch.save(saved, f'{out}/later_days.pt')
    print(f"later days: {len(edges) - n_old:,} edges (laundering {int((edges['label'][later] == 1).sum()):,}), "
          f"{len(x) - old.num_nodes} new nodes -> {out}/later_days.pt")


def pattern_attempts(cfg, edges):
    '''HI-Small patterns file (one block per attempt, one raw line per transaction) -> the (edge, attempt) pairs and the
    typology of every attempt.'''
    lines = pd.Series(open(f"{cfg['raw']}/HI-Small_Trans.csv").read().splitlines()[1:])
    lines = lines.iloc[np.argsort(lines.str[:16].to_numpy(), kind='stable')].reset_index(drop=True)   # the order of edges
    edge_of = pd.Series(lines.index, index=lines.to_numpy())
    edge_of = edge_of[~edge_of.index.duplicated()]
    attempts, typologies = [], []
    for text in open(f"{cfg['raw']}/HI-Small_Patterns.txt").read().splitlines():
        if text.startswith('BEGIN'):
            typologies.append(text.split(' - ')[1].split(':')[0])
        elif text and not text.startswith('END'):
            attempts.append((edge_of[text], len(typologies) - 1))
    attempts = torch.tensor(attempts)
    assert (edges['label'].to_numpy()[attempts[:, 0]] == 1).all(), 'a pattern line matched a transaction that is not laundering'
    return attempts, typologies


def step_communities(cfg, out):
    '''Louvain communities (Blondel et al. 2008) of the accounts, from the transactions before the cutoff: two accounts
    are tied by their number of transactions -> communities.pt, the community of every account.'''
    graph = torch.load(f'{out}/test_graph.pt', weights_only=False)
    src, dst = graph.edge_index[:, graph.edge_index[0] != graph.edge_index[1]].numpy()
    pairs, weight = np.unique(np.stack([np.minimum(src, dst), np.maximum(src, dst)]), axis=1, return_counts=True)
    accounts = nx.Graph()
    accounts.add_nodes_from(range(graph.num_nodes))
    accounts.add_weighted_edges_from(zip(*pairs.tolist(), weight.tolist()))
    community = torch.empty(graph.num_nodes, dtype=torch.long)
    for k, members in enumerate(nx.community.louvain_communities(accounts, seed=0)):
        community[list(members)] = k
    torch.save(community, f'{out}/communities.pt')
    print(f'communities: {int(community.max()) + 1:,} of {graph.num_nodes:,} accounts -> {out}/communities.pt')


@hydra.main(config_path='conf', config_name='prepare_data', version_base=None)
def main(cfg):
    cfg = OmegaConf.to_container(cfg, resolve=True)
    out = cfg['paths']['data']
    assert os.path.isdir(cfg['raw']), f"{cfg['raw']}: put the raw files there (README, 'Quick start'), or set raw=<folder>"
    os.makedirs(out, exist_ok=True)
    every = ('graphs',) if cfg['dataset']['name'] == 'elliptic' else ('graphs', 'rwpe', 'gfp_tuned')   # Elliptic++ uses neither rwpe nor the tuned sheet
    steps = every if cfg['step'] == 'all' else (cfg['step'],)
    done = {'graphs': f'{out}/test_graph.pt', 'rwpe': f"{out}/rwpe/rwpe_k{max(cfg['rwpe']['k'])}_test.pt",
            'gfp_tuned': f'{out}/gfp_variants/tuned.npy', 'later_days': f'{out}/later_days.pt',
            'communities': f'{out}/communities.pt'}
    for step in steps:
        if os.path.exists(done[step]):
            print(f'{step}: {done[step]} exists, skipping')
            continue
        print(f'=== {step} -> {out}', flush=True)
        {'graphs': step_graphs, 'rwpe': step_rwpe, 'gfp_tuned': step_gfp_tuned, 'later_days': step_later_days,
         'communities': step_communities}[step](cfg, out)


if __name__ == '__main__':
    main()
