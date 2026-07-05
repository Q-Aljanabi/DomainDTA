# test_dan2_true_cold.py
#
# TRUE cold-setting evaluation for model_dan2 (DomainDTA with interaction).
# Uses ONLY phase1_dan2_best.pth — no fine-tuning whatsoever.

import os, sys, csv, pickle, platform, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_HERE    = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

from script.DomainDTA import DomainDTA, DOMAIN_NAMES
from script.processed_datasets import (CustomDataSet, my_collate_fn,
                       build_drug_graph_cache, build_prot_graph_cache,
                       build_bindingdb_prot_graph_cache)
from metrics import calculate_metrics
from hyperparameter import HyperParameter

import warnings; warnings.filterwarnings('ignore')

# ── config ────────────────────────────────────────────────────────────────────
CKPT_DIR    = os.path.join(BASE_DIR, 'checkpoints')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
LOG_DIR     = os.path.join(BASE_DIR, 'log')
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

TEST_SPLITS = {
    'warm':         'warm',
    'cold_drug':    'unseen_drug',
    'cold_protein': 'unseen_prot',
    'cold_pair':    'unseen_pair',
}
# ─────────────────────────────────────────────────────────────────────────────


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


def make_loader(csv_path, drug_df, prot_df, mol2vec, protvec, cmap,
                drug_cache, prot_cache, hp, device):
    df      = pd.read_csv(csv_path)
    dataset = CustomDataSet(df, hp)
    collate = CollateWrapper(device, hp, drug_df, prot_df,
                             mol2vec, protvec, cmap, drug_cache, prot_cache)
    nw = 0 if platform.system() == 'Windows' else 4
    return DataLoader(
        dataset, batch_size=hp.Batch_size, shuffle=False,
        drop_last=False, num_workers=nw,
        collate_fn=collate, pin_memory=torch.cuda.is_available(),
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

        # dan2 forward — GRL off (lambda=0), ignore domain logits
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


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    set_seed(0)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOG_DIR,     exist_ok=True)

    console_path = os.path.join(LOG_DIR,     'dan2_true_cold_console.txt')
    csv_path     = os.path.join(RESULTS_DIR, 'dan2_true_cold_detailed.csv')
    summary_path = os.path.join(RESULTS_DIR, 'dan2_true_cold_summary.csv')

    def log(msg):
        print(msg)
        with open(console_path, 'a') as f:
            f.write(msg + '\n')

    log('=' * 65)
    log('DAN2 — TRUE COLD EVALUATION (phase1_dan2_best.pth, no fine-tuning)')
    log('=' * 65)
    log(f'Device     : {DEVICE}')
    log(f'Checkpoint : phase1_dan2_best.pth')
    log(f'Splits     : {list(TEST_SPLITS.keys())}')

    hp = HyperParameter()

    phase1_ckpt = os.path.join(CKPT_DIR, 'phase1_dan2_best.pth')
    if not os.path.exists(phase1_ckpt):
        log('[ERROR] phase1_dan2_best.pth not found!'); exit(1)

    # Write CSV header
    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerow(
            ['split', 'domain', 'MSE', 'MAE', 'RMSE', 'CI', 'rm2', 'Pearson', 'R2', 'N'])

    all_results = {name: {} for name in DOMAIN_NAMES}

    # ── outer loop: dataset ───────────────────────────────────────────────────
    for name in DOMAIN_NAMES:
        log(f'\n{"=" * 65}')
        log(f'Dataset : {name}  — building graph caches ...')
        try:
            (drug_df, prot_df, mol2vec, protvec,
             cmap, drug_cache, prot_cache) = load_resources(name, hp)
        except FileNotFoundError as e:
            log(f'  [SKIP] {e}'); continue

        # Load checkpoint once — same weights for all splits
        # use_interaction=False matches Phase 1 training
        model = DomainDTA(hp, DEVICE,
                          num_domains=len(DOMAIN_NAMES),
                          grl_lambda=0.0,
                          use_interaction=False)
        model = nn.DataParallel(model).to(DEVICE)
        model.load_state_dict(torch.load(phase1_ckpt, map_location=DEVICE))
        model.module.grl.set_lambda(0.0)
        log(f'  Loaded : {phase1_ckpt}  [TRUE COLD — no fine-tuning]')

        # ── inner loop: splits ────────────────────────────────────────────────
        for split_label, split_dir in TEST_SPLITS.items():
            test_csv = os.path.join(hp.data_root, name, split_dir, 'test.csv')
            if not os.path.exists(test_csv):
                log(f'  [{split_label:<14s}] test.csv not found — skipped')
                continue

            loader, n = make_loader(
                test_csv, drug_df, prot_df, mol2vec, protvec, cmap,
                drug_cache, prot_cache, hp, DEVICE)

            m = evaluate(model, loader, name, DEVICE)
            all_results[name][split_label] = m

            log(f'  [{split_label:<14s}] n={n:6d} | '
                f'MSE={m["MSE"]:.4f}  MAE={m["MAE"]:.4f}  '
                f'CI={m["CI"]:.4f}  rm2={m["rm2"]:.4f}  '
                f'Pearson={m["Pearson"]:.4f}  R2={m["R2"]:.4f}')

            with open(csv_path, 'a', newline='') as f:
                csv.writer(f).writerow([
                    split_label, name,
                    f'{m["MSE"]:.4f}', f'{m["MAE"]:.4f}', f'{m["RMSE"]:.4f}',
                    f'{m["CI"]:.4f}',  f'{m["rm2"]:.4f}',
                    f'{m["Pearson"]:.4f}', f'{m["R2"]:.4f}', m['N'],
                ])

    # ── per-split averages ────────────────────────────────────────────────────
    log(f'\n{"=" * 65}')
    log('AVERAGE ACROSS DATASETS — per split')
    header = (f'  {"split":<16s} | {"MSE":>7s} | {"MAE":>7s} | '
              f'{"CI":>7s} | {"rm2":>7s} | {"Pearson":>8s} | {"R2":>7s}')
    log(header)
    log('  ' + '-' * (len(header) - 2))

    split_avgs = {}
    for split_label in TEST_SPLITS:
        vals = [all_results[ds][split_label]
                for ds in DOMAIN_NAMES
                if split_label in all_results.get(ds, {})]
        if not vals:
            continue
        avg = {k: float(np.mean([v[k] for v in vals]))
               for k in ['MSE', 'MAE', 'CI', 'rm2', 'Pearson', 'R2']}
        split_avgs[split_label] = avg
        log(f'  {split_label:<16s} | '
            f'{avg["MSE"]:7.4f} | {avg["MAE"]:7.4f} | '
            f'{avg["CI"]:7.4f} | {avg["rm2"]:7.4f} | '
            f'{avg["Pearson"]:8.4f} | {avg["R2"]:7.4f}')

    # ── degradation vs warm ───────────────────────────────────────────────────
    if 'warm' in split_avgs:
        log(f'\n  Generalisation degradation vs warm (MAE delta %):')
        for sl in ['cold_drug', 'cold_protein', 'cold_pair']:
            if sl in split_avgs:
                w = split_avgs['warm']['MAE']
                c = split_avgs[sl]['MAE']
                log(f'    {sl:<16s}: {((c - w) / w) * 100:+.1f}%')

    # ── summary CSV ───────────────────────────────────────────────────────────
    with open(summary_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['split', 'MSE', 'MAE', 'CI', 'rm2', 'Pearson', 'R2'])
        for sl, avg in split_avgs.items():
            w.writerow([sl,
                        f'{avg["MSE"]:.4f}', f'{avg["MAE"]:.4f}',
                        f'{avg["CI"]:.4f}',  f'{avg["rm2"]:.4f}',
                        f'{avg["Pearson"]:.4f}', f'{avg["R2"]:.4f}'])

    log(f'\nDetailed CSV : {csv_path}')
    log(f'Summary CSV  : {summary_path}')
    log(f'Console log  : {console_path}')
    log(f'\n{"=" * 65}')
    log('DAN2 TRUE COLD EVALUATION COMPLETE')
    log('=' * 65)
