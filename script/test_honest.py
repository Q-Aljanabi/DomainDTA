# test_honest.py  — HARDENED VERSION
# ─────────────────────────────────────────────────────────────────────────────
# Honest evaluation: each checkpoint is tested ONLY against its own split.
# Refuses to run mismatched checkpoint/split combinations.
#
# Fixes vs previous version:
#   FIX A — Every risky step (checkpoint load, dataset load, batch eval) is
#           wrapped in try/except with FULL TRACEBACK logged to the console
#           file. A crash on one split/dataset no longer kills the whole run
#           or vanishes silently.
#   FIX B — Checkpoint/model shape mismatch (e.g. fuse_dim 512 vs 768 from an
#           interaction-on checkpoint) is caught explicitly and reported,
#           instead of raising an opaque RuntimeError.
#   FIX C — Final consolidated table across ALL splits x ALL datasets is
#           printed to console AND written to results/honest_eval_table.md,
#           with "—" for anything missing/failed, so you always see the full
#           picture even with partial results.
#
# Checkpoints expected:
#   checkpoints/multisplit_warm_best.pth
#   checkpoints/multisplit_unseen_drug_best.pth
#   checkpoints/multisplit_unseen_prot_best.pth
#   checkpoints/multisplit_unseen_pair_best.pth
#
# Usage:
#   python code/test_honest.py
#   python code/test_honest.py --split unseen_prot   # test one split only
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import csv
import pickle
import platform
import random
import argparse
import traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_HERE    = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

from script.DomainDTA import DomainDTA, DOMAIN_NAMES
from script.processed_datasets import (
    CustomDataSet, my_collate_fn,
    build_drug_graph_cache, build_prot_graph_cache,
    build_bindingdb_prot_graph_cache,
)
from metrics import calculate_metrics
from hyperparameter import HyperParameter

import warnings
warnings.filterwarnings('ignore')

VALID_SPLITS = ['warm', 'unseen_drug', 'unseen_prot', 'unseen_pair']
METRIC_COLS  = ['MSE', 'MAE', 'RMSE', 'CI', 'rm2', 'Pearson', 'R2']

CKPT_DIR    = os.path.join(BASE_DIR, 'checkpoints')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
LOG_DIR     = os.path.join(BASE_DIR, 'log')
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=VALID_SPLITS, default=None,
                    help='Test one split only. Omit to test all available.')
    return p.parse_args()


def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def set_seed(s=0):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class CollateWrapper:
    def __init__(self, device, hp, drug_df, prot_df,
                 mol2vec, protvec, cmap, drug_cache, prot_cache):
        self.device = device;   self.hp = hp
        self.drug_df = drug_df; self.prot_df = prot_df
        self.mol2vec = mol2vec; self.protvec = protvec
        self.cmap = cmap
        self.drug_cache = drug_cache
        self.prot_cache = prot_cache

    def __call__(self, batch):
        return my_collate_fn(batch, self.device, self.hp,
                              self.drug_df, self.prot_df,
                              self.mol2vec, self.protvec, self.cmap,
                              self.drug_cache, self.prot_cache)


def load_resources(name, hp):
    mol_dir  = os.path.join(hp.pretrained_root, name, f'{name}_chem_pretrained.pkl')
    prot_dir = os.path.join(hp.pretrained_root, name, f'{name}_esmc_pretrain.pkl')
    cmap_dir = os.path.join(hp.pretrained_root, name, f'{name}_esm2_contact_map.pkl')
    drug_df  = pd.read_csv(os.path.join(hp.data_root, name, f'{name}_drugs.csv'))
    prot_df  = pd.read_csv(os.path.join(hp.data_root, name, f'{name}_prots.csv'))
    mol2vec  = load_pickle(mol_dir)
    protvec  = load_pickle(prot_dir)
    cmap     = load_pickle(cmap_dir)
    drug_cache = build_drug_graph_cache(drug_df, mol2vec)
    prot_cache = (build_bindingdb_prot_graph_cache(prot_df, protvec, cmap)
                  if name == 'bindingDB'
                  else build_prot_graph_cache(prot_df, protvec, cmap))
    return drug_df, prot_df, mol2vec, protvec, cmap, drug_cache, prot_cache


def make_loader(csv_path, drug_df, prot_df, mol2vec, protvec,
                 cmap, drug_cache, prot_cache, hp, device):
    df      = pd.read_csv(csv_path)
    dataset = CustomDataSet(df, hp)
    collate = CollateWrapper(device, hp, drug_df, prot_df,
                              mol2vec, protvec, cmap, drug_cache, prot_cache)
    nw = 0 if platform.system() == 'Windows' else 4
    return DataLoader(
        dataset, batch_size=hp.Batch_size, shuffle=False,
        drop_last=False, num_workers=nw,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
    ), len(df)


@torch.no_grad()
def evaluate(model, loader, domain_name, device):
    model.eval()
    preds, labels = [], []
    for batch in loader:
        _, _, mol_mat, drug_mask, prot_mat, prot_mask, dg, pg, affinity = batch
        mol_mat   = mol_mat.to(device);   prot_mat  = prot_mat.to(device)
        drug_mask = drug_mask.to(device); prot_mask = prot_mask.to(device)
        dg = dg.to(device); pg = pg.to(device)

        aff_pred, _ = model(mol_mat, prot_mat, dg, pg, domain_name,
                             drug_mask=drug_mask, prot_mask=prot_mask,
                             return_interaction=False)
        preds  += aff_pred.cpu().reshape(-1).tolist()
        labels += affinity.cpu().tolist()

    p = np.array(preds)
    l = np.array(labels)
    mse, ci, rm2 = calculate_metrics(l, p)
    mae     = float(np.mean(np.abs(p - l)))
    rmse    = float(np.sqrt(mse))
    pearson = float(np.corrcoef(p, l)[0, 1]) if len(p) > 1 else 0.0
    ss_res  = float(np.sum((l - p) ** 2))
    ss_tot  = float(np.sum((l - np.mean(l)) ** 2))
    r2      = 1.0 - ss_res / (ss_tot + 1e-8)
    return {'MSE': mse, 'MAE': mae, 'RMSE': rmse,
            'CI': ci, 'rm2': rm2, 'Pearson': pearson, 'R2': r2,
            'N': len(p)}


def load_checkpoint_safely(ckpt_path, hp, log):
    """Build the model and load the checkpoint, catching shape/key mismatches
    explicitly instead of letting them crash the whole run."""
    model = DomainDTA(hp, DEVICE,
                       num_domains=len(DOMAIN_NAMES),
                       grl_lambda=0.0,
                       use_interaction=False)
    model = nn.DataParallel(model).to(DEVICE)

    try:
        state = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(state)
    except RuntimeError as e:
        log(f'  [FATAL] checkpoint/model mismatch loading {ckpt_path}')
        log(f'          This usually means the checkpoint was trained with a '
            f'different fuse_dim (e.g. use_interaction=True -> 768d) than the '
            f'512d model being built here.')
        log(f'          Underlying error: {e}')
        return None
    except Exception:
        log(f'  [FATAL] unexpected error loading checkpoint {ckpt_path}')
        log(traceback.format_exc())
        return None

    model.module.grl.set_lambda(0.0)
    return model


def make_table(all_results, splits_to_run):
    """Build a markdown table: rows = split x dataset, cols = metrics."""
    lines = []
    header = ['Split', 'Dataset', 'N'] + METRIC_COLS
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))

    for split in splits_to_run:
        ds_results = all_results.get(split, {})
        if not ds_results:
            lines.append(f'| {split} | *(no results — checkpoint missing or failed)* | ' +
                          ' | '.join(['—'] * (len(header) - 2)) + ' |')
            continue
        for name in DOMAIN_NAMES:
            if name not in ds_results:
                lines.append(f'| {split} | {name} | ' +
                              ' | '.join(['—'] * (len(header) - 2)) + ' |')
                continue
            m = ds_results[name]
            row = [split, name, str(m['N'])] + [f'{m[k]:.4f}' for k in METRIC_COLS]
            lines.append('| ' + ' | '.join(row) + ' |')
        # split average row
        vals = list(ds_results.values())
        if vals:
            avg = {k: float(np.mean([v[k] for v in vals])) for k in METRIC_COLS}
            n_tot = sum(v['N'] for v in vals)
            row = [f'**{split}**', '**AVG**', str(n_tot)] + [f'**{avg[k]:.4f}**' for k in METRIC_COLS]
            lines.append('| ' + ' | '.join(row) + ' |')

    return '\n'.join(lines)


if __name__ == '__main__':
    args = parse_args()
    set_seed(0)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOG_DIR,     exist_ok=True)

    splits_to_run = [args.split] if args.split else VALID_SPLITS

    console_path = os.path.join(LOG_DIR,     'honest_eval_console.txt')
    csv_path     = os.path.join(RESULTS_DIR, 'honest_eval_detailed.csv')
    summary_path = os.path.join(RESULTS_DIR, 'honest_eval_summary.csv')
    table_path   = os.path.join(RESULTS_DIR, 'honest_eval_table.md')

    def log(msg):
        print(msg)
        with open(console_path, 'a') as f:
            f.write(str(msg) + '\n')

    log('=' * 70)
    log('HONEST EVALUATION — each checkpoint tested on its OWN split only')
    log('=' * 70)
    log(f'Device  : {DEVICE}')
    log(f'Splits  : {splits_to_run}')

    hp = HyperParameter()

    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerow(
            ['split', 'domain', 'MSE', 'MAE', 'RMSE',
             'CI', 'rm2', 'Pearson', 'R2', 'N'])

    all_results = {}

    for split in splits_to_run:
        ckpt_path = os.path.join(CKPT_DIR, f'multisplit_{split}_best.pth')

        if not os.path.exists(ckpt_path):
            log(f'\n[SKIP] {split}: checkpoint not found at {ckpt_path}')
            log(f'       Run: CUDA_VISIBLE_DEVICES=X python code/train_multisplit.py --split {split}')
            continue

        log(f'\n{"=" * 70}')
        log(f'Split    : {split}')
        log(f'Checkpoint: {ckpt_path}')
        log(f'Test set : {split}/test.csv (MATCHED — honest)')

        all_results[split] = {}

        for name in DOMAIN_NAMES:
            test_csv = os.path.join(hp.data_root, name, split, 'test.csv')
            if not os.path.exists(test_csv):
                log(f'  [{name}] test.csv not found — skipped')
                continue

            log(f'\n  Dataset: {name} — loading resources ...')
            try:
                (drug_df, prot_df, mol2vec, protvec,
                 cmap, drug_cache, prot_cache) = load_resources(name, hp)
            except Exception:
                log(f'  [SKIP] {name}: failed to load resources')
                log(traceback.format_exc())
                continue

            # load checkpoint fresh for each dataset (catches shape mismatch)
            model = load_checkpoint_safely(ckpt_path, hp, log)
            if model is None:
                log(f'  [SKIP] {name}: checkpoint failed to load — see FATAL above')
                continue

            try:
                loader, n = make_loader(
                    test_csv, drug_df, prot_df, mol2vec, protvec,
                    cmap, drug_cache, prot_cache, hp, DEVICE)

                m = evaluate(model, loader, name, DEVICE)
            except Exception:
                log(f'  [SKIP] {name}: evaluation crashed')
                log(traceback.format_exc())
                continue

            all_results[split][name] = m

            log(f'  {name:10s} n={n:6d} | '
                f'MSE={m["MSE"]:.4f}  MAE={m["MAE"]:.4f}  '
                f'CI={m["CI"]:.4f}  rm2={m["rm2"]:.4f}  '
                f'Pearson={m["Pearson"]:.4f}  R2={m["R2"]:.4f}')

            with open(csv_path, 'a', newline='') as f:
                csv.writer(f).writerow([
                    split, name,
                    f'{m["MSE"]:.4f}', f'{m["MAE"]:.4f}', f'{m["RMSE"]:.4f}',
                    f'{m["CI"]:.4f}',  f'{m["rm2"]:.4f}',
                    f'{m["Pearson"]:.4f}', f'{m["R2"]:.4f}', m['N'],
                ])

    # ── summary ───────────────────────────────────────────────────────────
    log(f'\n{"=" * 70}')
    log('SUMMARY — averages across datasets per split')
    log(f'  {"split":<16s} | {"MSE":>7s} | {"MAE":>7s} | '
        f'{"CI":>7s} | {"rm2":>7s} | {"Pearson":>8s} | {"R2":>7s}')
    log('  ' + '-' * 62)

    with open(summary_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['split', 'MSE', 'MAE', 'CI', 'rm2', 'Pearson', 'R2'])
        for split, ds_results in all_results.items():
            if not ds_results:
                continue
            vals = list(ds_results.values())
            avg  = {k: float(np.mean([v[k] for v in vals]))
                    for k in ['MSE', 'MAE', 'CI', 'rm2', 'Pearson', 'R2']}
            log(f'  {split:<16s} | '
                f'{avg["MSE"]:7.4f} | {avg["MAE"]:7.4f} | '
                f'{avg["CI"]:7.4f} | {avg["rm2"]:7.4f} | '
                f'{avg["Pearson"]:8.4f} | {avg["R2"]:7.4f}')
            w.writerow([split,
                        f'{avg["MSE"]:.4f}', f'{avg["MAE"]:.4f}',
                        f'{avg["CI"]:.4f}',  f'{avg["rm2"]:.4f}',
                        f'{avg["Pearson"]:.4f}', f'{avg["R2"]:.4f}'])

    # ── consolidated table (console + markdown file) ───────────────────────
    table_md = make_table(all_results, VALID_SPLITS)
    log('\n' + '=' * 70)
    log('CONSOLIDATED TABLE — all splits x all datasets')
    log('=' * 70)
    log(table_md)

    with open(table_path, 'w') as f:
        f.write('# Honest Cold-Split Evaluation — Consolidated Results\n\n')
        f.write(table_md + '\n')

    log(f'\nDetailed : {csv_path}')
    log(f'Summary  : {summary_path}')
    log(f'Table    : {table_path}')
    log('=' * 70)
    log('HONEST EVALUATION COMPLETE')
