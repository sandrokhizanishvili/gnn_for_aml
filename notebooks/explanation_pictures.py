"""GNNExplainer picture of one transaction: the transaction, its strongest neighbour transactions and those of its own
laundering attempt; below, the weights of all of them. Used by later_days_results.ipynb and random_split_results.ipynb."""
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

TOP = 20   # the strongest arrows drawn; every transaction of the same attempt is drawn too
BLUE, GREY = '#0072B2', '#B0B0B0'
COLOURS = {'same attempt': '#D55E00', 'other laundering': '#CC79A7', 'licit, one step': '#4D4D4D',
           'licit, two steps': '#009E73'}


def draw(ax, hist_ax, weights, edges, e, title, mirror=False):
    """Transaction e and its strongest neighbour transactions, labelled weight (number of transactions).
    weights: edge_weights.csv of mode=explain; edges: src and dst by edge_id."""
    t = weights[weights.transaction == e].copy()
    t['u'], t['v'] = edges.src.reindex(t.edge_id).to_numpy(), edges.dst.reindex(t.edge_id).to_numpy()
    S, R = edges.loc[e, ['src', 'dst']].astype(int)
    t['group'] = np.where(t.kind != 'licit', t.kind, np.where(t.v.isin([S, R]), 'licit, one step', 'licit, two steps'))

    # Parallel transactions of one group are one arrow at their strongest weight; one of the same attempt is its own.
    t['own'] = np.where(t.group == 'same attempt', t.edge_id, -1)
    arrows = (t.groupby(['u', 'v', 'group', 'own', 'later_day']).weight.agg(weight='max', n='size').reset_index()
              .sort_values('weight', ascending=False).reset_index(drop=True))
    shown = arrows[(arrows.index < TOP) | (arrows.group == 'same attempt')].assign(link=False)
    loose = set(shown.v) - set(shown.u) - {S, R}   # accounts a shown arrow pays that are not linked to the transaction
    links = arrows[arrows.u.isin(loose) & arrows.v.isin([S, R])].drop_duplicates('u').assign(link=True)
    shown = pd.concat([shown, links])

    graph = nx.MultiDiGraph([(S, R)] + list(zip(shown.u, shown.v)))
    side = -1 if mirror else 1
    pos = nx.spring_layout(graph, pos={S: (-side / 2, 0), R: (side / 2, 0)}, fixed=[S, R], k=0.7, seed=0)
    nx.draw_networkx_edges(graph, pos, edgelist=[(S, R)], edge_color=BLUE, width=4, arrowsize=20, ax=ax)
    bent = {frozenset((S, R)): 0}   # arrows already drawn between two accounts; the transaction is the straight one
    for r in shown.itertuples():
        k = bent[frozenset((r.u, r.v))] = bent.get(frozenset((r.u, r.v)), -1) + 1
        rad = 0.15 * ((k + 1) // 2) * (1 if k % 2 else -1) * (1 if r.u < r.v else -1)   # 0, +0.15, -0.15, +0.3, ...
        nx.draw_networkx_edges(graph, pos, edgelist=[(r.u, r.v)], ax=ax, connectionstyle=f'arc3,rad={rad}',
                               edge_color=GREY if r.link else COLOURS[r.group], width=1.2 if r.link else 0.5 + 4 * r.weight,
                               style='dashed' if r.later_day else 'solid')
        if not r.link:   # the label sits in the middle of the arrow, or above an account paying itself
            p, q = pos[r.u], pos[r.v]
            xy = (p + q) / 2 + rad / 2 * np.array([q[1] - p[1], p[0] - q[0]]) if r.u != r.v else p + [0, 0.12]
            ax.text(*xy, f'{r.weight:.2f} ({r.n})', fontsize=9, ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.85))
    nx.draw_networkx_nodes(graph, pos, nodelist=[n for n in graph if n not in (S, R)], node_size=90, node_color='lightgrey', ax=ax)
    nx.draw_networkx_nodes(graph, pos, nodelist=[S], node_size=220, node_color='black', node_shape='s', ax=ax)
    nx.draw_networkx_nodes(graph, pos, nodelist=[R], node_size=220, node_color='black', ax=ax)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=26, pad=12)

    hist_ax.hist([t.weight[t.group == g] for g in COLOURS], bins=np.linspace(0, 1, 41), stacked=True, color=list(COLOURS.values()))
    hist_ax.axvline(arrows.weight.head(TOP).min(), color='black', linestyle='--', linewidth=1.2)
    hist_ax.set_xlim(0, 1)
    hist_ax.set_xlabel(f'GNNExplainer weight (dashed line: the weakest of the top {TOP} arrows)', fontsize=12)
    hist_ax.set_ylabel('transactions', fontsize=12)
    hist_ax.spines[['top', 'right']].set_visible(False)


LEGEND = ([Line2D([], [], color='black', marker=m, linestyle='', markersize=9, label=name) for m, name in (('s', 'sender'), ('o', 'receiver'))]
          + [Line2D([], [], color=c, linewidth=2.5, label=g) for g, c in {'the transaction': BLUE, **COLOURS, f'link, below top {TOP}': GREY}.items()]
          + [Line2D([], [], color='black', linewidth=2, linestyle='--', label='after the cutoff')])
