'''Reading data/ (the output of prepare_data.py): the three cumulative snapshots, the edge-column sets, the node
encodings, the tuned GFP sheet, the train + val graph of the final retrain, the 93-column matrix of the tabular models.'''
import copy
import json
import random

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree

from pipeline.gfp import normalise_gfp_sheet

SPLITS = ('train', 'val', 'test')
BASE_NODE_DIM = 6                          # the entity one-hots every run has; a node encoding comes after them
NODE_ENCODINGS = ('none', 'rwpe8', 'rwpe16')


def set_seed(seed):
    '''Seed python, numpy and torch: weights, neighbour samples and mini-batch order become reproducible.'''
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_graphs(data_dir, gfp_sheet='default', splits=SPLITS):
    '''The snapshots and the column sets {none | base | gfp | full} -> (graphs, col_sets, node_dim).
    tuned replaces the GFP block by gfp_variants/tuned.npy, normalised on the train rows. Tuning passes splits
    ('train', 'val'): the test snapshot is never read.'''
    assert gfp_sheet == 'default' or tuple(splits) == SPLITS, 'the tuned GFP sheet is aligned with all three snapshots'
    graphs = {split: torch.load(f'{data_dir}/{split}_graph.pt', weights_only=False) for split in splits}
    meta = json.load(open(f'{data_dir}/feature_meta.json'))
    n_base, n_gfp = len(meta['BASE_EDGE_COLS']), len(meta['GFP_FEAT_COLS'])   # HI-Small: 20 + 61; Elliptic++: 14 + 41
    assert graphs['train'].edge_attr.shape[1] == n_base + n_gfp, 'edge_attr must be the baseline columns, then the GFP columns'

    if gfp_sheet == 'tuned':
        gfp_cols = json.load(open(f'{data_dir}/gfp_variants/tuned_cols.json'))
        sheet = np.load(f'{data_dir}/gfp_variants/tuned.npy')
        n_train, n_all = graphs['train'].edge_index.shape[1], graphs['test'].edge_index.shape[1]
        n_gfp = len(gfp_cols)
        assert sheet.shape == (n_all, n_gfp), f'tuned sheet {sheet.shape}: one row per edge of the test snapshot, {n_gfp} columns'
        sheet = torch.from_numpy(normalise_gfp_sheet(sheet, gfp_cols, n_train))
        for g in graphs.values():
            g.edge_attr = torch.cat([g.edge_attr[:, :n_base], sheet[:g.edge_index.shape[1]]], dim=1)

    base_idx = list(range(n_base))
    gfp_idx = list(range(n_base, n_base + n_gfp))
    col_sets = {'none': [], 'base': base_idx, 'gfp': gfp_idx, 'full': base_idx + gfp_idx}
    print(f"edge_attr width {len(col_sets['full'])} (base {n_base} + gfp {n_gfp}, sheet {gfp_sheet})")
    for split, g in graphs.items():
        n_eval, n_pos = int(g.eval_mask.sum()), int((g.y[g.eval_mask] == 1).sum())
        print(f'{split:<5} nodes={g.num_nodes:,} edges={g.edge_index.shape[1]:,} '
              f'evaluated={n_eval:,} laundering={n_pos:,} ({n_pos / n_eval:.4%})')
    return graphs, col_sets, graphs['train'].x.shape[1]


def set_node_encoding(graphs, node_encoding, data_dir):
    '''graph.x <- [entity one-hots || rwpe<k> columns of that snapshot]; returns the node dim (6 or 6 + k).'''
    assert node_encoding in NODE_ENCODINGS, f'unknown node encoding {node_encoding!r}; choose from {NODE_ENCODINGS}'
    for split, graph in graphs.items():
        if node_encoding != 'none':
            k = int(node_encoding[len('rwpe'):])
            enc = torch.load(f'{data_dir}/rwpe/rwpe_k{k}_{split}.pt', weights_only=True).float()
            assert enc.shape == (graph.num_nodes, k), f'{split}: encoding {tuple(enc.shape)} != ({graph.num_nodes}, {k})'
            graph.x = torch.cat([graph.x, enc], dim=1)
    return graphs['train'].x.shape[1]


def make_trainval_graph(graphs):
    '''The final-retrain training graph: the val snapshot with every labelled train and val edge evaluated.'''
    train, val = graphs['train'], graphs['val']
    n_train, n_all = train.edge_index.shape[1], val.edge_index.shape[1]
    assert torch.equal(val.edge_index[:, :n_train], train.edge_index), 'val snapshot must start with the train edges'
    y = val.y.clone()
    y[:n_train] = train.y   # the val snapshot holds the train labels as -1
    labelled = y >= 0   # Elliptic++: a transaction without a label is a neighbour only, as in mode train
    assert 'tx_id' in val or bool(labelled.all()), 'every train+val edge must carry a 0/1 label'
    print(f'train+val graph: edges={n_all:,} (train {n_train:,} + val {n_all - n_train:,}) laundering={int((y == 1).sum()):,}')
    graph = Data(x=val.x, edge_index=val.edge_index, edge_attr=val.edge_attr, edge_time=val.edge_time, y=y,
                 eval_mask=labelled, num_nodes=val.num_nodes)
    if 'tx_id' in val:
        graph.tx_id = val.tx_id
    return graph


def rewire(graphs):
    '''Random rewiring: every account keeps its number of partners, but the partners are random. The receivers are shuffled
    among the (sender, receiver) pairs, so all transactions of a pair move together; payments of an account to itself
    stay. Every run gets the same graph.'''
    pairs, pair_of_edge = torch.unique(graphs['test'].edge_index, dim=1, return_inverse=True)
    other = (pairs[0] != pairs[1]).nonzero().squeeze(1)   # the pairs of two different accounts
    receiver = pairs[1].clone()
    receiver[other] = pairs[1][other][torch.randperm(len(other), generator=torch.Generator().manual_seed(0))]
    receiver = receiver[pair_of_edge]   # per edge of the test snapshot; the other snapshots are its first edges
    for graph in graphs.values():
        graph.edge_index = torch.stack([graph.edge_index[0], receiver[:graph.edge_index.shape[1]]])


def to_noise(graphs, field):
    '''graph.edge_attr or graph.x becomes standard normal noise: one row per edge or account, the same in every snapshot.'''
    noise = torch.randn(graphs['test'][field].shape, generator=torch.Generator().manual_seed(0))
    for graph in graphs.values():
        graph[field] = noise[:len(graph[field])]


def use_whole_graph(graphs, data_dir, later_days, split_method):
    '''Transductive setting: every split gets every edge of the test snapshot (+ the later days, never scored) and keeps
    its own scored edges and labels, or takes those of a random or community split. Returns the label of every edge.'''
    n_train, n_val, n_before = (len(graphs[s].y) for s in SPLITS)
    labels = torch.cat([graphs['train'].y, graphs['val'].y[n_train:], graphs['test'].y[n_val:]])
    whole = graphs['test']
    if later_days:
        whole, later_labels = add_later_days(whole, data_dir)
        labels = torch.cat([labels, later_labels])
    graphs['test'] = whole
    n_all = whole.edge_index.shape[1]
    for split in ('train', 'val'):
        own = graphs[split]
        n_own = own.edge_index.shape[1]
        assert torch.equal(whole.edge_index[:, :n_own], own.edge_index) and torch.equal(whole.edge_attr[:n_own], own.edge_attr), \
            f'{split} snapshot must be the first edges of the test snapshot'
        graph = copy.copy(whole)
        graph.eval_mask = torch.cat([own.eval_mask, torch.zeros(n_all - n_own, dtype=torch.bool)])
        graph.y = torch.cat([own.y, torch.full((n_all - n_own,), -1, dtype=own.y.dtype)])
        graphs[split] = graph
        print(f'{split:<5} transductive: edges={n_all:,} evaluated={int(graph.eval_mask.sum()):,}')
    if split_method == 'random_transactions':
        random_split(graphs, labels, n_before)
    if split_method == 'random_attempts':
        random_split(graphs, labels, n_before, laundering_attempts(data_dir))
    if split_method == 'communities':
        community_split(graphs, labels, n_before, data_dir)
    return labels


def laundering_attempts(data_dir):
    '''(edge_id, attempt, typology) of every transaction of every laundering attempt of the patterns file.'''
    later = torch.load(f'{data_dir}/later_days.pt', weights_only=False)
    attempts = pd.DataFrame(later['attempts'].numpy(), columns=['edge_id', 'attempt'])
    return attempts.assign(typology=np.array(later['typologies'])[attempts['attempt']])


def transactions(graphs, n_before):
    '''Before the cutoff: the transaction of every edge, the first edge of every transaction, and the fractions of the
    scored transactions where train and val end in the temporal split. HI-Small: an edge is a transaction.'''
    whole = graphs['test']
    tx = whole.tx_id[:n_before].numpy() if 'tx_id' in whole else np.arange(n_before)
    _, first, of_edge = np.unique(tx, return_index=True, return_inverse=True)
    scored = np.array([int(graphs[s].eval_mask[first].sum()) for s in SPLITS])
    return of_edge, first, np.cumsum(scored)[:2] / scored.sum()


def random_split(graphs, labels, n_before, attempts=None):
    '''Stratified random split of the transactions before the cutoff, with the fractions of the temporal split. With
    attempts, every laundering attempt then goes whole to one split, each typology divided apart. Every run gets the
    same split.'''
    of_edge, first, cuts = transactions(graphs, n_before)
    label_of_tx = labels[:n_before].numpy()[first]
    rng, split_of_tx = np.random.default_rng(0), np.full(len(first), -1)
    for label in (0, 1):
        rows = rng.permutation(np.flatnonzero(label_of_tx == label))
        for k, part in enumerate(np.split(rows, (cuts * len(rows)).astype(int))):
            split_of_tx[part] = k
    split_of = torch.full((len(labels),), -1)
    split_of[:n_before] = torch.from_numpy(split_of_tx[of_edge])
    if attempts is not None:
        attempts = attempts[attempts['edge_id'] < n_before]
        for _, of_typology in attempts.groupby('typology', sort=False):
            ids = rng.permutation(of_typology['attempt'].unique())
            for k, part in enumerate(np.split(ids, (cuts * len(ids)).astype(int))):
                split_of[of_typology['edge_id'][of_typology['attempt'].isin(part)].to_numpy()] = k
    set_split(graphs, labels, split_of)


def community_split(graphs, labels, n_before, data_dir):
    '''Whole communities of accounts (communities.pt) go to one split: in random order they fill train, then val, then
    test, up to the fractions of the temporal split. A transaction is scored in the split of its sender (Elliptic++: the
    sender of its first edge). Every run gets the same split.'''
    of_edge, first, cuts = transactions(graphs, n_before)
    community = torch.load(f'{data_dir}/communities.pt').numpy()
    src, dst = graphs['test'].edge_index[:, :n_before].numpy()
    label = labels[:n_before].numpy()
    sender, scored = src[first], label[first] >= 0   # per transaction
    sent = np.bincount(community[sender[scored]], minlength=len(community))
    order = np.random.default_rng(0).permutation(len(sent))
    split_of_community = np.empty(len(sent), dtype=np.int64)
    split_of_community[order] = np.searchsorted(cuts, np.cumsum(sent[order]) / scored.sum())
    split_of_account = split_of_community[community]
    between = split_of_account[src] != split_of_account[dst]
    print(f'edges between two splits: {between.sum():,} (laundering {int((label[between] == 1).sum()):,})')
    split_of = torch.full((len(labels),), -1)
    split_of[:n_before] = torch.from_numpy(split_of_account[sender][of_edge])
    set_split(graphs, labels, split_of)


def set_split(graphs, labels, split_of):
    '''Every graph scores the labelled edges of its own split: split_of is 0 / 1 / 2 for train / val / test, -1 for never
    scored.'''
    for k, split in enumerate(SPLITS):
        graph = copy.copy(graphs[split])
        graph.eval_mask = (split_of == k) & (labels >= 0)
        graph.y = torch.where(graph.eval_mask, labels, -1)
        graphs[split] = graph
        n_eval, n_pos = int(graph.eval_mask.sum()), int((graph.y == 1).sum())
        print(f'{split:<5} split: evaluated={n_eval:,} laundering={n_pos:,} ({n_pos / n_eval:.4%})')


def add_later_days(test, data_dir):
    '''The test snapshot with the transactions after the cutoff appended as neighbours (never scored); their labels.'''
    later = torch.load(f'{data_dir}/later_days.pt', weights_only=False)
    n_later = later['edge_index'].shape[1]
    assert later['edge_attr'].shape[1] == test.edge_attr.shape[1] and later['x'].shape[1] == test.x.shape[1], \
        'later_days.pt holds the default edge and node columns: no node encoding, tuned GFP sheet or port numbers'
    graph = Data(x=torch.cat([test.x, later['x']]), edge_index=torch.cat([test.edge_index, later['edge_index']], dim=1),
                 edge_attr=torch.cat([test.edge_attr, later['edge_attr']]), edge_time=torch.cat([test.edge_time, later['edge_time']]),
                 y=torch.cat([test.y, torch.full((n_later,), -1, dtype=test.y.dtype)]),
                 eval_mask=torch.cat([test.eval_mask, torch.zeros(n_later, dtype=torch.bool)]), num_nodes=len(test.x) + len(later['x']))
    if 'tx_id' in test:
        graph.tx_id = torch.cat([test.tx_id, later['tx_id']])
    print(f"test + later days: edges={graph.edge_index.shape[1]:,} (later {n_later:,}) evaluated={int(graph.eval_mask.sum()):,}")
    return graph, later['label']


def port_numbers(node, neighbour):
    '''Per edge, the rank (from 0) of `neighbour` among the distinct neighbours of `node`, by first transaction;
    parallel edges share a number. The edges must be sorted by time.'''
    pairs = pd.DataFrame({'node': node, 'neighbour': neighbour})
    first = pairs.drop_duplicates()
    first = first.assign(port=first.groupby('node').cumcount())
    return pairs.merge(first, how='left', on=['node', 'neighbour'])['port'].to_numpy()


def add_port_numbers(graphs, col_sets):
    '''edge_attr <- [edge_attr || in-port || out-port] per snapshot (Egressy et al. 2024), standardised on the train
    snapshot. The two columns join every column set: message passing and readout.'''
    ports = {}
    for split, graph in graphs.items():
        assert bool((graph.edge_time.diff() >= 0).all()), f'{split}: port numbers need the edges sorted by time'
        src, dst = graph.edge_index.numpy()
        ports[split] = torch.tensor(np.stack([port_numbers(dst, src), port_numbers(src, dst)], axis=1), dtype=torch.float32)
    mean, std = ports['train'].mean(0), ports['train'].std(0)
    first_col = graphs['train'].edge_attr.shape[1]
    for split, graph in graphs.items():
        graph.edge_attr = torch.cat([graph.edge_attr, (ports[split] - mean) / std], dim=1)
        print(f'{split:<5} largest in-port / out-port: {ports[split].max(0).values.int().tolist()}')
    for name, cols in col_sets.items():
        col_sets[name] = cols + [first_col, first_col + 1]


def transaction_weight(tx):
    '''Per edge, 1 / (edges of its transaction), scaled to mean 1: every transaction counts once in a loss.'''
    _, index, edges_of_tx = np.unique(tx, return_inverse=True, return_counts=True)
    weight = 1 / edges_of_tx[index]
    return (weight / weight.mean()).astype(np.float32)


def degree_histograms(graph):
    '''[in-degree, out-degree] histograms of the graph trained on: PNA calibrates conv_in and conv_out with them.'''
    dst, src = graph.edge_index[1], graph.edge_index[0]
    return [torch.bincount(degree(nodes, num_nodes=graph.num_nodes, dtype=torch.long)) for nodes in (dst, src)]


def load_matrix(graphs):
    '''The tabular inputs: X [n_edges, 93] = edge_attr || x[src] || x[dst] of the largest snapshot loaded, y of every
    edge, rows {split: slice}. Snapshots are cumulative, so split s is the rows [n_{s-1}, n_s).'''
    splits = list(graphs)
    full = graphs[splits[-1]]
    src, dst = full.edge_index[0].numpy(), full.edge_index[1].numpy()
    x = full.x.numpy()
    X = np.hstack([full.edge_attr.numpy(), x[src], x[dst]]).astype(np.float32)
    y, rows, start = np.full(len(X), -1, dtype=np.int64), {}, 0
    for split in splits:
        g = graphs[split]
        stop = g.edge_index.shape[1]
        assert not g.eval_mask[:start].any() and g.eval_mask[start:].all(), f'{split}: evaluated edges are not its own window'
        y[start:stop] = g.y[start:stop].numpy()
        rows[split], start = slice(start, stop), stop
    assert (y >= 0).all() and not np.isnan(X).any()
    print(f'matrix {X.shape} | ' + ' | '.join(f'{s} rows {r.start:,}-{r.stop - 1:,} laundering {int(y[r].sum()):,}' for s, r in rows.items()))
    return X, y, rows
