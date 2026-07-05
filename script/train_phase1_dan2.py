# train_phase1_dan2.py — Phase 1 for model_dan2 (interaction-aware backbone)
#
# KEY FIX vs previous version:
#   use_interaction=False  ← trains a clean 512d backbone WITHOUT the
#   bilinear interaction map.  The interaction module is added fresh in
#   Phase 2 (train_phase2.py).  Running Phase 1 with use_interaction=True
#   injects random noise into every feature vector from epoch 1, which is
#   why the previous run converged to MSE ~0.18 instead of ~0.06.
#
# Produces: checkpoints/phase1_dan2_best.pth   (separate from model_dan ckpt)
#           log/phase1_dan2_train.csv
#           log/phase1_dan2_valid.csv
#           log/phase1_dan2_console.txt

import os, random, pickle, csv, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from script.DomainDTA import DomainDTA, DOMAIN_NAMES
from script.processed_datasets import (CustomDataSet, my_collate_fn,
                       build_drug_graph_cache, build_prot_graph_cache,
                       build_bindingdb_prot_graph_cache)
from metrics import calculate_metrics
from hyperparameter import HyperParameter
import warnings; warnings.filterwarnings('ignore')

# ── helpers ─────────────────────────────────────────────────────────────────

def load_pickle(path):
    with open(path, 'rb') as f: return pickle.load(f)

def set_seed(s=0):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def compute_lambda(step, total, max_lam=1.0):
    p = step / max(total, 1)
    return max_lam * (2.0 / (1.0 + np.exp(-10 * p)) - 1.0)

# ── data loading ─────────────────────────────────────────────────────────────

class CollateWrapper:
    def __init__(self, device, hp, drug_df, prot_df,
                 mol2vec, protvec, cmap, drug_cache, prot_cache):
        self.device     = device;   self.hp      = hp
        self.drug_df    = drug_df;  self.prot_df = prot_df
        self.mol2vec    = mol2vec;  self.protvec = protvec
        self.cmap       = cmap
        self.drug_cache = drug_cache
        self.prot_cache = prot_cache

    def __call__(self, batch):
        return my_collate_fn(batch, self.device, self.hp,
                             self.drug_df, self.prot_df,
                             self.mol2vec, self.protvec, self.cmap,
                             self.drug_cache, self.prot_cache)

def build_loader(name, split, hp, device):
    root     = os.path.join(hp.data_root, name, split)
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
                  if name == 'bindingDB' else
                  build_prot_graph_cache(prot_df, protvec, cmap))

    df      = pd.read_csv(os.path.join(root, 'train.csv'))
    dataset = CustomDataSet(df, hp)
    collate = CollateWrapper(device, hp, drug_df, prot_df,
                             mol2vec, protvec, cmap, drug_cache, prot_cache)
    import platform
    nw = 0 if platform.system() == 'Windows' else 4
    return DataLoader(dataset, batch_size=hp.Batch_size, shuffle=True,
                      drop_last=True, num_workers=nw,
                      collate_fn=collate, pin_memory=False)

# ── validation ───────────────────────────────────────────────────────────────

def validate(model, loader, domain_name, domain_idx, device, num_domains):
    model.eval()
    preds, labels, dc, dt = [], [], 0, 0
    with torch.no_grad():
        for batch in loader:
            _, _, mol_mat, drug_mask, prot_mat, prot_mask, dg, pg, affinity = batch
            mol_mat   = mol_mat.to(device);    prot_mat  = prot_mat.to(device)
            drug_mask = drug_mask.to(device);  prot_mask = prot_mask.to(device)
            dg = dg.to(device); pg = pg.to(device); affinity = affinity.to(device)

            # use_interaction=False → forward returns (aff_pred, dom_logits) only
            aff_pred, dom_logits = model(mol_mat, prot_mat, dg, pg, domain_name,
                                         drug_mask=drug_mask, prot_mask=prot_mask,
                                         return_interaction=False)
            preds  += aff_pred.cpu().squeeze().tolist()
            labels += affinity.cpu().tolist()
            dc += (dom_logits.argmax(1) == domain_idx).sum().item()
            dt += len(affinity)

    mse, ci, rm2 = calculate_metrics(np.array(labels), np.array(preds))
    return mse, ci, rm2, dc / max(dt, 1)

# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    set_seed(0)
    hp     = HyperParameter()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── logging (separate files from model_dan Phase 1) ──
    log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'log')
    os.makedirs(log_dir, exist_ok=True)
    log_path     = os.path.join(log_dir, 'phase1_dan2_train.csv')
    val_log_path = os.path.join(log_dir, 'phase1_dan2_valid.csv')
    console_path = os.path.join(log_dir, 'phase1_dan2_console.txt')

    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'aff_loss', 'dom_loss', 'lambda'])
    with open(val_log_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'dataset', 'mse', 'ci', 'rm2', 'dom_acc'])

    def log(msg):
        print(msg)
        with open(console_path, 'a') as f: f.write(msg + '\n')

    log(f'Device: {device}')
    SPLIT = 'unseen_drug'
    log(f'\nBuilding loaders + caching graphs (split={SPLIT}) ...')

    loaders = {}
    for name in DOMAIN_NAMES:
        try:
            loaders[name] = build_loader(name, SPLIT, hp, device)
            log(f'  {name}: {len(loaders[name].dataset)} train pairs')
        except FileNotFoundError as e:
            log(f'  [SKIP] {name}: {e}')

    active_domains = list(loaders.keys())
    num_domains    = len(active_domains)
    log(f'\nActive domains: {active_domains}')

    if num_domains == 0:
        log('[ERROR] No datasets loaded.'); exit(1)

    # ── FIX: use_interaction=False ──────────────────────────────────────────
    # This trains a clean 512d backbone.  Phase 2 loads this checkpoint and
    # adds the interaction module on top (use_interaction=True).
    # Running with use_interaction=True here would inject random bilinear
    # noise into every 768d feature vector, crippling convergence.
    # ────────────────────────────────────────────────────────────────────────
    model = DomainDTA(hp, device, num_domains=num_domains,
                      grl_lambda=0.0,
                      use_interaction=False)           # ← CRITICAL FIX
    model = nn.DataParallel(model).to(device)

    # verify fuse_dim is 512, not 768
    assert model.module.fuse_dim == 512, (
        f'Expected fuse_dim=512 (interaction OFF) but got {model.module.fuse_dim}. '
        f'Check use_interaction=False was applied.')
    log(f'fuse_dim confirmed: {model.module.fuse_dim}  (interaction OFF ✓)')

    optimizer = torch.optim.Adam(model.parameters(), lr=hp.Learning_rate,
                                  betas=(0.9, 0.999), weight_decay=1e-5)

    steps_per_epoch = sum(len(l) for l in loaders.values())
    total_steps     = steps_per_epoch * hp.Epoch
    global_step     = 0
    lam             = 0.0
    best_avg_mse    = 1e9
    patience        = 0

    # ── separate checkpoint from model_dan to avoid overwriting ──
    ckpt_dir  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    save_path = os.path.join(ckpt_dir, 'phase1_dan2_best.pth')   # ← distinct name

    log(f'\nPhase 1 (dan2) training — {hp.Epoch} epochs, {num_domains} domains')
    log(f'Checkpoint will be saved to: {save_path}')
    log('=' * 60)

    from tqdm import tqdm

    for epoch in range(1, hp.Epoch + 1):
        model.train()
        aff_sum, dom_sum, n = 0.0, 0.0, 0
        iters = {name: iter(loaders[name]) for name in active_domains}
        pbar  = tqdm(total=steps_per_epoch, desc=f'Epoch {epoch:3d}',
                     ncols=100, leave=True)

        while True:
            done = 0
            for d_idx, name in enumerate(active_domains):
                try:
                    batch = next(iters[name])
                except StopIteration:
                    done += 1; continue

                _, _, mol_mat, drug_mask, prot_mat, prot_mask, dg, pg, affinity = batch
                mol_mat   = mol_mat.to(device);    prot_mat  = prot_mat.to(device)
                drug_mask = drug_mask.to(device);  prot_mask = prot_mask.to(device)
                dg = dg.to(device); pg = pg.to(device); affinity = affinity.to(device)

                lam = compute_lambda(global_step, total_steps, hp.grl_max_lambda)
                model.module.grl.set_lambda(lam)

                dom_label = torch.full((len(affinity),), d_idx,
                                       dtype=torch.long, device=device)

                # use_interaction=False → returns (aff_pred, dom_logits) only
                aff_pred, dom_logits = model(mol_mat, prot_mat, dg, pg, name,
                                              drug_mask=drug_mask,
                                              prot_mask=prot_mask,
                                              return_interaction=False)

                loss_aff = F.mse_loss(aff_pred.squeeze(), affinity)
                loss_dom = F.cross_entropy(dom_logits, dom_label)
                loss     = loss_aff + hp.domain_loss_weight * loss_dom

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                aff_sum += loss_aff.item()
                dom_sum += loss_dom.item()
                n += 1; global_step += 1

                pbar.set_postfix({
                    'aff': f'{loss_aff.item():.4f}',
                    'dom': f'{loss_dom.item():.4f}',
                    'lam': f'{lam:.3f}',
                    'ds' : name[:3]
                })
                pbar.update(1)

            if done == num_domains:
                pbar.close(); break

        avg_aff = aff_sum / max(n, 1)
        avg_dom = dom_sum / max(n, 1)
        msg = f'Epoch {epoch:3d} | aff={avg_aff:.4f} | dom={avg_dom:.4f} | lambda={lam:.3f}'
        log(msg)
        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, avg_aff, avg_dom, lam])

        if epoch % 5 == 0:
            mse_list = []
            for d_idx, name in enumerate(active_domains):
                mse, ci, rm2, da = validate(model, loaders[name], name,
                                            d_idx, device, num_domains)
                mse_list.append(mse)
                msg = (f'  {name:10s} mse={mse:.4f} ci={ci:.4f} '
                       f'rm2={rm2:.4f} dom_acc={da:.3f} '
                       f'(chance={1/num_domains:.3f})')
                log(msg)
                with open(val_log_path, 'a', newline='') as f:
                    csv.writer(f).writerow([epoch, name, mse, ci, rm2, da])

            avg_mse = float(np.mean(mse_list))
            log(f'  Avg MSE: {avg_mse:.4f}')

            if avg_mse < best_avg_mse:
                best_avg_mse = avg_mse; patience = 0
                torch.save(model.state_dict(), save_path)
                log(f'  -> checkpoint saved: {save_path}')
            else:
                patience += 1
                if patience >= hp.max_patience // 5:
                    log(f'Early stop at epoch {epoch}'); break

    log(f'\nPhase 1 (dan2) done. Best avg MSE={best_avg_mse:.4f}')
    log(f'Checkpoint : {save_path}')
    log(f'Logs       : {log_dir}')
