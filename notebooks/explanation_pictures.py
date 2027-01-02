"""GNNExplainer picture of one transaction: the transaction, its strongest neighbour transactions and those of its own
laundering attempt; below, the weights of all of them. Used by explanations_results.ipynb."""
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path
from matplotlib.transforms import Bbox

TOP = 20   # the strongest arrows drawn; every transaction of the same attempt is drawn too
BLUE, GREY = '#0072B2', '#B0B0B0'
COLOURS = {'same attempt': '#D55E00', 'other laundering': '#CC79A7', 'licit, one step': '#4D4D4D',
           'licit, two steps': '#009E73'}


def draw(ax, hist_ax, weights, edges, e, title, mirror=False, top=TOP, label_size=9, spread=1.0, label_at=0.5, loop=0, separate=False, also=()):
    """Transaction e and its strongest neighbour transactions, labelled weight (number of transactions).
    weights: edge_weights.csv of mode=explain; edges: src and dst by edge_id; hist_ax None = no histogram; spread > 1 places
    the accounts further apart; label_at: where the label sits on an arrow, from its start (0) to its end (1); loop: the size of the arrow of an account that
    pays itself, as a share of the picture (0 = the small loop of networkx); separate: one arrow per
    transaction, labelled with its weight only, and only the top ones are drawn; also: the transactions drawn
    dashed although they are below the top (with separate)."""
    t = weights[weights.transaction == e].copy()
    t['u'], t['v'] = edges.src.reindex(t.edge_id).to_numpy(), edges.dst.reindex(t.edge_id).to_numpy()
    S, R = edges.loc[e, ['src', 'dst']].astype(int)
    t['group'] = np.where(t.kind != 'licit', t.kind, np.where(t.v.isin([S, R]), 'licit, one step', 'licit, two steps'))

    # Parallel transactions of one group are one arrow at their strongest weight; one of the same attempt is its own.
    t['own'] = np.where(separate | (t.group == 'same attempt'), t.edge_id, -1)
    arrows = (t.groupby(['u', 'v', 'group', 'own', 'later_day']).weight.agg(weight='max', n='size').reset_index()
              .sort_values('weight', ascending=False).reset_index(drop=True))
    shown = arrows[(arrows.index < top) | (not separate) & (arrows.group == 'same attempt') | arrows.own.isin(also)].assign(link=False)
    shown['later_day'] |= shown.own.isin(also)
    payers = shown.u[shown.u != shown.v] if loop else shown.u
    loose = set(shown.v) - set(payers) - {S, R}   # accounts a shown arrow pays that are not linked to the transaction
    links = arrows[arrows.u.isin(loose) & arrows.v.isin([S, R])].drop_duplicates('u').assign(link=True)
    shown = pd.concat([shown, links])

    graph = nx.MultiDiGraph([(S, R)] + list(zip(shown.u, shown.v)))
    side = -1 if mirror else 1
    pos = nx.spring_layout(nx.Graph(graph) if separate else graph, pos={S: (-side * spread / 2, 0), R: (side * spread / 2, 0)}, fixed=[S, R], k=0.7 * spread, seed=0)
    nx.draw_networkx_edges(graph, pos, edgelist=[(S, R)], edge_color=BLUE, width=4, arrowsize=20, ax=ax)
    bent = {frozenset((S, R)): 0}   # arrows already drawn between two accounts; the transaction is the straight one
    labels = []
    for r in shown.itertuples():
        if loop and r.u == r.v:   # a large loop on the side with the most room
            p = np.array(pos[r.u])
            size = loop * np.ptp(np.array(list(pos.values())), axis=0).max() * (1 + (0.35 if separate else 0.5) * bent.get(r.u, 0))
            bent[r.u] = bent.get(r.u, 0) + 1
            busy = np.sort([np.arctan2(*(np.array(pos[n]) - p)[::-1]) for n in set(graph.predecessors(r.u)) | set(graph.successors(r.u)) if n != r.u])
            gaps = np.diff(np.append(busy, busy[0] + 2 * np.pi))
            middle = busy[gaps.argmax()] + gaps.max() / 2
            out, side = np.array([np.cos(middle), np.sin(middle)]), np.array([-np.sin(middle), np.cos(middle)])
            curve = [p + 0.12 * size * out, p + size * (1.3 * out + 0.9 * side), p + size * (1.3 * out - 0.9 * side), p + 0.12 * size * out]
            ax.add_patch(FancyArrowPatch(path=Path(curve, [Path.MOVETO] + 3 * [Path.CURVE4]), arrowstyle='-|>', mutation_scale=14, fill=False, color=COLOURS[r.group],
                                         linewidth=0.5 + 4 * r.weight, linestyle='--' if r.later_day else '-', zorder=1))
            ax.update_datalim(curve)
            ax.autoscale_view()
            labels.append([p + size * out, f'{r.weight:.2f}' if separate else f'{r.weight:.2f} ({r.n})'])
            continue
        k = bent[frozenset((r.u, r.v))] = bent.get(frozenset((r.u, r.v)), -1) + 1
        rad = (0.16 if separate else 0.25) * ((k + 1) // 2) * (1 if k % 2 else -1) * (1 if r.u < r.v else -1)   # 0, +0.25, -0.25, +0.5, ...
        nx.draw_networkx_edges(graph, pos, edgelist=[(r.u, r.v)], ax=ax, connectionstyle=f'arc3,rad={rad}',
                               edge_color=GREY if r.link else COLOURS[r.group], width=1.2 if r.link else 0.5 + 4 * r.weight,
                               style='dashed' if r.later_day else 'solid')
        if not r.link:   # the label sits on the curved arrow at label_at, or above an account paying itself
            p, q = pos[r.u], pos[r.v]
            bow = 2 * label_at * (1 - label_at) * rad * np.array([q[1] - p[1], p[0] - q[0]])
            if separate:   # many arrows between two accounts bend far out: keep them inside the picture
                ax.update_datalim([(p + q) / 2 + 0.6 * rad * np.array([q[1] - p[1], p[0] - q[0]])])
                ax.autoscale_view()
            labels.append([p + label_at * (q - p) + bow if r.u != r.v else p + [0, 0.12 * spread], f'{r.weight:.2f}' if separate else f'{r.weight:.2f} ({r.n})'])
    nx.draw_networkx_nodes(graph, pos, nodelist=[n for n in graph if n not in (S, R)], node_size=90, node_color='lightgrey', ax=ax)
    nx.draw_networkx_nodes(graph, pos, nodelist=[S], node_size=220, node_color='black', node_shape='s', ax=ax)
    nx.draw_networkx_nodes(graph, pos, nodelist=[R], node_size=220, node_color='black', ax=ax)
    ax.set_aspect('equal')
    ax.axis('off')
    texts = [ax.text(*xy, text, fontsize=label_size, ha='center', va='center',
                     bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.85)) for xy, text in labels]
    ax.apply_aspect()
    renderer = ax.figure.canvas.get_renderer()
    dots = [Bbox.from_bounds(*(ax.transData.transform(pos[n]) - 6), 12, 12) for n in graph]   # the accounts, which stay
    for _ in range(300):   # labels that overlap another label or an account on the page move apart, a step at a time
        boxes = [t.get_window_extent(renderer) for t in texts]
        moved = False
        for i, label in enumerate(texts):
            for j, other in [(j, b) for j, b in enumerate(boxes) if j != i] + [(-1, b) for b in dots]:
                if boxes[i].overlaps(other):
                    d = boxes[i].get_points().mean(0) - other.get_points().mean(0)
                    d = d / np.hypot(*d) if np.hypot(*d) > 0 else np.array([0.0, 1.0 if j < i else -1.0])   # same spot: opposite ways
                    label.set_position(ax.transData.inverted().transform(ax.transData.transform(label.get_position()) + d))
                    moved = True
        if not moved:
            break
    ax.set_title(title, fontsize=26, pad=12)
    if hist_ax is None:
        return

    hist_ax.hist([t.weight[t.group == g] for g in COLOURS], bins=np.linspace(0, 1, 41), stacked=True, color=list(COLOURS.values()))
    hist_ax.axvline(arrows.weight.head(top).min(), color='black', linestyle='--', linewidth=1.2)
    hist_ax.set_xlim(0, 1)
    hist_ax.set_xlabel(f'GNNExplainer weight (dashed line: the weakest of the top {top} arrows)', fontsize=12)
    hist_ax.set_ylabel('transactions', fontsize=12)
    hist_ax.spines[['top', 'right']].set_visible(False)


def legend(top=TOP, size=9):
    '''The legend handles of draw.'''
    return ([Line2D([], [], color='black', marker=m, linestyle='', markersize=size, label=name) for m, name in (('s', 'sender'), ('o', 'receiver'))]
            + [Line2D([], [], color=c, linewidth=2.5, label=g) for g, c in {'the transaction': BLUE, **COLOURS, f'link, below top {top}': GREY}.items()]
            + [Line2D([], [], color='black', linewidth=2, linestyle='--', label='after the cutoff')])


LEGEND = legend()
