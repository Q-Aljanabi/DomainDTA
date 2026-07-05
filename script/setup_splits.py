"""
setup_splits.py
---------------
Run ONCE to generate all cold/warm splits for all datasets.

Usage:
    python code/setup_splits.py          (from Domains_DTA/)
    python setup_splits.py               (from code/)

Expects datasets already copied to:
    Domains_DTA/datasets/{davis,kiba,metz,bindingDB}/data.csv
"""

import os
import pandas as pd

SEED = 41
DATASETS = ['davis', 'kiba', 'metz', 'bindingDB']
BASE = os.path.dirname(os.path.abspath(__file__))

# FIX: DATA_ROOT goes one level UP from code/ to find datasets/
# Works whether script is run from code/ or Domains_DTA/
_candidate_root = os.path.join(BASE, 'datasets')
_parent_root    = os.path.join(os.path.dirname(BASE), 'datasets')
DATA_ROOT = _candidate_root if os.path.isdir(_candidate_root) else _parent_root

# ── column name detection ───────────────────────────────────────────────────
DRUG_COL_CANDIDATES = ['compound_iso_smiles', 'smiles', 'drug_smiles', 'SMILES', 'drug_id', 'drug_seq']

# FIX: target_sequence BEFORE target_smiles.
# bindingDB has both columns; target_smiles is nearly unique per row (SMILES strings),
# which caused all 3 cold splits to produce identical test sets.
# target_sequence is the correct entity key for protein identity grouping.
PROT_COL_CANDIDATES = ['target_key', 'protein_key', 'target_id', 'prot_key',
                        'prot_id', 'prot_seq', 'target_sequence', 'target_smiles']


def detect_col(df, candidates, label):
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        f'Cannot find {label} column. '
        f'Available columns: {list(df.columns)}\n'
        f'Tried: {candidates}'
    )


# ── split functions ─────────────────────────────────────────────────────────

def create_fold(df, fold_seed, frac):
    train_frac, val_frac, test_frac = frac
    test      = df.sample(frac=test_frac, replace=False, random_state=fold_seed)
    train_val = df[~df.index.isin(test.index)]
    val       = train_val.sample(frac=val_frac / (1 - test_frac), replace=False, random_state=1)
    train     = train_val[~train_val.index.isin(val.index)]
    return {
        'train': train.reset_index(drop=True),
        'valid': val.reset_index(drop=True),
        'test':  test.reset_index(drop=True),
    }


def create_fold_setting_cold(df, fold_seed, frac, entities):
    if isinstance(entities, str):
        entities = [entities]
    train_frac, val_frac, test_frac = frac

    test_entity_instances = [
        df[e].drop_duplicates()
              .sample(frac=test_frac, replace=False, random_state=fold_seed)
              .values
        for e in entities
    ]

    test = df.copy()
    for entity, instances in zip(entities, test_entity_instances):
        test = test[test[entity].isin(instances)]

    if len(test) == 0:
        raise ValueError(f'No test samples found for entities={entities}.')

    train_val = df.copy()
    for i, e in enumerate(entities):
        train_val = train_val[~train_val[e].isin(test_entity_instances[i])]

    val_entity_instances = [
        train_val[e].drop_duplicates()
                    .sample(frac=val_frac / (1 - test_frac), replace=False, random_state=fold_seed)
                    .values
        for e in entities
    ]

    val = train_val.copy()
    for entity, instances in zip(entities, val_entity_instances):
        val = val[val[entity].isin(instances)]

    if len(val) == 0:
        raise ValueError(f'No validation samples found for entities={entities}.')

    train = train_val.copy()
    for i, e in enumerate(entities):
        train = train[~train[e].isin(val_entity_instances[i])]

    return {
        'train': train.reset_index(drop=True),
        'valid': val.reset_index(drop=True),
        'test':  test.reset_index(drop=True),
    }


def save_split(fold_dict, out_dir, split_name, dataset):
    os.makedirs(out_dir, exist_ok=True)
    for part in ['train', 'valid', 'test']:
        fold_dict[part].to_csv(os.path.join(out_dir, f'{part}.csv'), index=False)
    tr = fold_dict['train'].shape
    va = fold_dict['valid'].shape
    te = fold_dict['test'].shape
    print(f'  [{dataset}] {split_name:12s} -> train{tr} valid{va} test{te}')


# ── main ────────────────────────────────────────────────────────────────────

def main():
    print('=' * 60)
    print('Domains_DTA -- generating all splits')
    print(f'Seed      : {SEED}')
    print(f'Datasets  : {DATASETS}')
    print(f'DATA_ROOT : {DATA_ROOT}')
    print('=' * 60)

    for dataset in DATASETS:
        data_path = os.path.join(DATA_ROOT, dataset, 'data.csv')
        if not os.path.exists(data_path):
            print(f'\n[SKIP] {dataset}: data.csv not found at {data_path}')
            continue

        print(f'\n{dataset.upper()}')
        df = pd.read_csv(data_path)
        print(f'  Loaded {len(df)} rows')
        print(f'  Columns: {list(df.columns)}')

        drug_col = detect_col(df, DRUG_COL_CANDIDATES, 'drug/SMILES')
        prot_col = detect_col(df, PROT_COL_CANDIDATES, 'protein/target')
        print(f'  Drug col: {drug_col!r}  |  Protein col: {prot_col!r}')

        base = os.path.join(DATA_ROOT, dataset)

        # 1. Warm
        warm = create_fold(df, SEED, [0.8, 0.1, 0.1])
        save_split(warm, os.path.join(base, 'warm'), 'warm', dataset)

        # 2. Unseen drug
        cold_drug = create_fold_setting_cold(df, SEED, [0.8, 0.1, 0.1], [drug_col])
        save_split(cold_drug, os.path.join(base, 'unseen_drug'), 'unseen_drug', dataset)

        # 3. Unseen protein
        cold_prot = create_fold_setting_cold(df, SEED, [0.8, 0.1, 0.1], [prot_col])
        save_split(cold_prot, os.path.join(base, 'unseen_prot'), 'unseen_prot', dataset)

        # 4. Unseen pair
        cold_pair = create_fold_setting_cold(df, SEED, [0.8, 0.1, 0.1], [prot_col, drug_col])
        save_split(cold_pair, os.path.join(base, 'unseen_pair'), 'unseen_pair', dataset)

    print('\n' + '=' * 60)
    print('All splits generated.')
    print('  datasets/{dataset}/{warm,unseen_drug,unseen_prot,unseen_pair}/')
    print('  each containing train.csv, valid.csv, test.csv')
    print('=' * 60)


if __name__ == '__main__':
    main()