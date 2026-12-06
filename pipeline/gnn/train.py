'''GNN training: neighbour-sampling loaders, prediction, the epoch loop (validation threshold sweep, best
checkpoint, resume.pt after every epoch), the fixed-epoch retrain of the final mode, scoring of the three splits.'''
import os
import random
import time

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch_geometric.data import Data, HeteroData
from torch_geometric.loader import LinkNeighborLoader

from pipeline.data import SPLITS, set_seed, transaction_weight
from pipeline.gnn.model import device
from pipeline.metrics import compute_metrics, epoch_row, per_transaction, weighted_bce

FORWARD, REVERSE = ('node', 'to', 'node'), ('node', 'rev_to', 'node')   # the two edge types of reverse_mp


# ---------------------------------------------------------------- loaders and prediction

def make_loader(graph, shuffle, mp_idx, readout_idx, r):
    '''Neighbour-sampling loader over a split's evaluated edges + their readout features (looked up by input_id).
    The features are kept on the GPU; the neighbours are sampled on the CPU.'''
    mp_graph = Data(x=graph.x.to(device), edge_index=graph.edge_index, edge_time=graph.edge_time.to(device),
                    num_nodes=graph.num_nodes, edge_attr=graph.edge_attr[:, mp_idx].to(device) if len(mp_idx) > 0 else None)
    seed_mask = graph.eval_mask
    seed_feats = graph.edge_attr[seed_mask][:, readout_idx].to(device)
    seed_index = graph.edge_index[:, seed_mask]
    if r['reverse_mp']:   # every edge also flipped, as a second edge type: num_neighbors are drawn per direction
        both = HeteroData()
        both['node'].x = mp_graph.x
        for edge_type, edge_index in ((FORWARD, graph.edge_index), (REVERSE, graph.edge_index.flip(0))):
            both[edge_type].edge_index = edge_index
            if mp_graph.edge_attr is not None:
                both[edge_type].edge_attr = mp_graph.edge_attr
        mp_graph, seed_index = both, (FORWARD, seed_index)
    kwargs = dict(num_neighbors=r['num_neighbors'], batch_size=r['batch_size'], shuffle=shuffle,
                  edge_label_index=seed_index, edge_label=graph.y[seed_mask].float())
    if r['num_workers'] > 0:
        kwargs.update(num_workers=int(r['num_workers']), persistent_workers=False)
    loader = LinkNeighborLoader(mp_graph, **kwargs)
    loader.seed_tx = loader.seed_weight = None
    if 'tx_id' in graph:   # Elliptic++: a transaction is several seed edges; it is scored once and counts once in the loss
        loader.seed_tx = graph.tx_id[seed_mask]
        loader.seed_weight = torch.from_numpy(transaction_weight(loader.seed_tx.numpy())).to(device)
    return loader, seed_feats


def make_loaders(graphs, mp_idx, readout_idx, r, splits=SPLITS):
    '''One (loader, seed_feats) pair per split; train is shuffled, val / test are not.'''
    return {split: make_loader(graphs[split], split == 'train', mp_idx, readout_idx, r) for split in splits}


def seed_edges(batch):
    '''Where a batch holds its seed edges: in itself, or in its forward edge type under reverse_mp.'''
    return batch[FORWARD] if isinstance(batch, HeteroData) else batch


def forward_batch(model, batch, seed_feats):
    batch = batch.to(device)
    edges = seed_edges(batch)
    feats = seed_feats[edges.input_id.cpu()].to(device)
    if isinstance(batch, HeteroData):
        logits = model(batch['node'].x, edges.edge_index, edges.get('edge_attr'), edges.edge_label_index, feats,
                       batch[REVERSE].edge_index, batch[REVERSE].get('edge_attr'))
    else:
        logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.edge_label_index, feats)
    return logits, edges.edge_label


@torch.no_grad()
def predict(model, loader, seed_feats):
    '''Labels, probabilities and seed positions (input_id) of every seed edge of the loader; of every transaction
    when the loader has seed_tx.'''
    model.eval()
    labels, probs, positions = [], [], []
    iter(loader)   # discarded: the thesis runs drew one extra shuffle permutation here (tqdm), kept for the same random stream
    for batch in loader:
        logits, y = forward_batch(model, batch, seed_feats)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.cpu().numpy())
        positions.append(seed_edges(batch).input_id.cpu().numpy())
    y, p, positions = np.concatenate(labels).astype(int), np.concatenate(probs), np.concatenate(positions)
    if loader.seed_tx is None:
        return y, p, positions
    return per_transaction(y, p, positions, loader.seed_tx.numpy()[positions])


def score_all_splits(model, loaders, graphs, threshold, seed):
    '''Score train, val and test once at the threshold -> {split: metrics}, {split: {edge_id, y, prob}}.'''
    set_seed(seed)   # the same neighbour samples every time a model is scored
    metrics, preds = {}, {}
    for split in SPLITS:
        loader, seed_feats = loaders[split]
        y, p, positions = predict(model, loader, seed_feats)
        eval_positions = graphs[split].eval_mask.nonzero().squeeze(1).numpy()
        metrics[split] = compute_metrics(y, p, threshold)
        preds[split] = {'edge_id': eval_positions[positions], 'y': y, 'prob': p}
    return metrics, preds


# ---------------------------------------------------------------- the epoch loops

def train_epoch(model, loader, feats, optimizer, criterion, scaler):
    '''One pass over the loader in train mode; returns the mean mini-batch loss.'''
    model.train()
    total, count = 0.0, 0
    iter(loader)   # discarded: same random stream as the thesis runs (see predict)
    for batch in loader:
        optimizer.zero_grad()
        logits, y = forward_batch(model, batch, feats)
        if loader.seed_weight is not None:
            criterion.weight = loader.seed_weight[seed_edges(batch).input_id]
        loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total, count = total + float(loss.detach()) * len(y), count + len(y)
    return total / max(1, count)


def make_optimizer(model, r):
    '''Adam, the recipe's schedule (cosine over the epochs, or constant) and the gradient scaler (used only in mixed precision).'''
    optimizer = torch.optim.Adam(model.parameters(), lr=r['lr'], weight_decay=r['weight_decay'])
    scaler = torch.amp.GradScaler(device.type, enabled=r['mixed_precision'])
    if r['lr_schedule'] == 'constant':
        return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.0), scaler
    return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=r['epochs']), scaler


def save_resume(path, model, optimizer, scheduler, scaler, loop_state):
    '''resume.pt: model, optimizer, scheduler, scaler, every RNG state and the loop state, written atomically.'''
    rng = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
           'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    state = dict(loop_state, model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 scaler=scaler.state_dict(), rng=rng)
    tmp = f'{path}.tmp{os.getpid()}'
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_resume(path, model, optimizer, scheduler, scaler):
    '''The inverse of save_resume; returns the loop state, or None when there is nothing to resume from.'''
    if not os.path.exists(path):
        return None
    state = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    scaler.load_state_dict(state['scaler'])
    random.setstate(state['rng']['python'])
    np.random.set_state(state['rng']['numpy'])
    torch.set_rng_state(state['rng']['torch'])
    if state['rng']['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['rng']['cuda'])
    print(f"resumed from {path}: {len(state['history'])} epochs done")
    return state


def train_one_run(model, loaders, out_dir, r, save_best=True, report=None, score_train=True):
    '''The epoch loop: val scored every epoch (train too when score_train), threshold swept on val, best epoch by
    r['select_metric'] (best.pt when save_best), resumable. A search passes report(best score so far, epoch), which
    may stop the trial. Returns (history rows, best_epoch, best_threshold).'''
    metric = r['select_metric']
    splits = ('train', 'val') if score_train else ('val',)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([r['pos_weight']], device=device))
    optimizer, scheduler, scaler = make_optimizer(model, r)
    history, stopped, best = [], False, (-1.0, 0, 0.5)   # best = (score, epoch, threshold)
    resume_path = f'{out_dir}/resume.pt'
    state = load_resume(resume_path, model, optimizer, scheduler, scaler)
    if state is not None:
        history, stopped, best = state['history'], state['stopped'], tuple(state['best'])
    for epoch in range(len(history) + 1, r['epochs'] + 1):
        if stopped:
            break
        t0 = time.time()
        lr_now = optimizer.param_groups[0]['lr']
        loss_batches = train_epoch(model, *loaders['train'], optimizer, criterion, scaler)
        scored = {split: predict(model, *loaders[split])[:2] for split in splits}
        if not all(np.isfinite(p).all() for _, p in scored.values()):
            print(f'non-finite predictions at epoch {epoch}: the run diverged, training stops here')
            stopped = True   # no early stopping otherwise
        else:
            row = epoch_row(epoch, *scored.get('train', (None, None)), *scored['val'], r['pos_weight'], t0)
            row.update(train_loss_batches=loss_batches, lr=lr_now)
            threshold = row['threshold']
            is_best = row[f'val_{metric}'] > best[0]
            if is_best:
                best = (row[f'val_{metric}'], epoch, threshold)
                if save_best:
                    torch.save(model.state_dict(), f'{out_dir}/best.pt')
            for split, (y, p) in scored.items():   # every metric, per epoch
                for name, value in compute_metrics(y, p, threshold).items():
                    row.setdefault(f'{split}_{name}', value)
            history.append(row)
            loss, f1, pr_auc = (' / '.join(f"{row[f'{split}_{name}']:.4f}" for split in splits) for name in ('loss', 'f1', 'pr_auc'))
            print(f"epoch {epoch:03d} | loss {loss} | F1 {f1} @ {threshold:.3f} | PR-AUC {pr_auc} | {row['seconds']:.0f}s | "
                  f"RAM {psutil.Process().memory_info().rss / 2**30:.1f}GB   ({' / '.join(splits)})"
                  + ('   * new best' if is_best else ''), flush=True)
            scheduler.step()
        save_resume(resume_path, model, optimizer, scheduler, scaler, dict(history=history, stopped=stopped, best=best))
        pd.DataFrame(history).to_csv(f'{out_dir}/history.csv', index=False)
        if report is not None and not stopped and epoch < r['epochs']:   # after the last epoch the trial is complete
            report(best[0], epoch)
    print(f'best validation {metric} {best[0]:.4f} at epoch {best[1]} (threshold {best[2]:.3f}) | {len(history)} of {r["epochs"]} epochs run')
    return history, best[1], best[2]


def train_fixed_epochs(model, fit_loader, out_dir, r, stop_epoch, eval_loaders):
    '''The final retrain: stop_epoch epochs on the train + val loader, no model selection; train and val scored for
    the curves only (val is training data here). Resumable. Writes final.pt, history.csv.'''
    loader, feats = fit_loader
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([r['pos_weight']], device=device))
    optimizer, scheduler, scaler = make_optimizer(model, r)
    resume_path = f'{out_dir}/resume.pt'
    state = load_resume(resume_path, model, optimizer, scheduler, scaler)
    history = state['history'] if state is not None else []
    for epoch in range(len(history) + 1, stop_epoch + 1):
        t0 = time.time()
        lr_now = optimizer.param_groups[0]['lr']
        loss = train_epoch(model, loader, feats, optimizer, criterion, scaler)
        row = {'epoch': epoch, 'train_loss_batches': loss, 'lr': lr_now}
        for split, (eval_loader, eval_feats) in eval_loaders.items():
            y, p, _ = predict(model, eval_loader, eval_feats)
            assert np.isfinite(p).all(), f'non-finite {split} predictions at epoch {epoch}: the retrain diverged'
            row[f'{split}_loss'] = weighted_bce(y, p, r['pos_weight'])
            row[f'{split}_pr_auc'] = float(average_precision_score(y, p))
        row['seconds'] = time.time() - t0
        history.append(row)
        print(f"epoch {epoch:03d}/{stop_epoch} | batch loss {loss:.4f} | lr {lr_now:.2e} | "
              f"train PR-AUC {row['train_pr_auc']:.4f} | val (seen) PR-AUC {row['val_pr_auc']:.4f} | {row['seconds']:.0f}s", flush=True)
        scheduler.step()
        save_resume(resume_path, model, optimizer, scheduler, scaler, dict(history=history))
    torch.save(model.state_dict(), f'{out_dir}/final.pt')
    pd.DataFrame(history).to_csv(f'{out_dir}/history.csv', index=False)
    return history
