# DomainDTA: Rethinking Cold-Split Evaluation for Multi-Domain Drug-Target Affinity Prediction

Official code for **"DomainDTA: Rethinking Cold-Split Evaluation for Multi-Domain Drug-Target Affinity Prediction."**

Drug-target affinity (DTA) prediction is usually trained and evaluated on a single benchmark dataset, and cold-start evaluation (predicting affinity for entirely novel drugs or proteins) is often measured inconsistently across the literature. This repo contains:

- **DomainDTA**, a multi-domain adversarial architecture that trains a single joint model across four heterogeneous binding datasets (Davis, KIBA, Metz, BindingDB) using a Gradient Reversal Layer (GRL) for cross-dataset feature alignment and per-dataset Kolmogorov-Arnold Network (KAN) affinity heads.
- A **matched-split evaluation protocol** that fixes a subtle but severe leakage bug affecting multi-dataset / transfer-learning DTA models: evaluating a single checkpoint across multiple cold splits can silently leak up to 100% of nominally held-out entities into the training pool, inflating reported cold-protein performance.
- A documented **Davis benchmark artifact**: several annotated kinase point-mutant targets (e.g. `ABL1(T315I)`) share the identical reference sequence as their wild type, making the mutation invisible to any sequence-based model trained on this data.

## Repository structure

```
DomainDTA/
├── script/
│   ├── DomainDTA.py            # Model definition: dual graph+sequence encoders,
│   │                            # GatedFusion, cross-modal attention, GRL + domain
│   │                            # classifier, per-dataset KAN affinity heads
│   ├── hyperparameter.py        # HyperParameter config (paths, dims, batch size, etc.)
│   ├── kan.py                   # Kolmogorov-Arnold Network layer implementation
│   ├── metrics.py                # MSE / CI / r_m^2 metric calculations
│   ├── processed_datasets.py     # Dataset class, collate function, drug/protein graph caches
│   ├── setup_splits.py           # Builds the warm / unseen-drug / unseen-protein / unseen-pair
│   │                            # splits per dataset
│   ├── train_phase1_dan2.py      # Training entry point (joint multi-dataset training)
│   ├── test_honest.py            # Matched-split ("honest") evaluation: each checkpoint
│   │                            # tested only against its own split
│   ├── test_multispilt.py        # Naive single-checkpoint evaluation across all splits
│   │                            # (used to quantify the leakage bug — see paper Sec. IV-B)
│   └── test_dan2_true_cold.py    # Additional cold-split evaluation utility
├── drug_space_kde.png            # UMAP/KDE visualization of drug embedding space
├── protein_space_kde222.png      # UMAP/KDE visualization of protein embedding space
├── LICENSE
└── README.md
```

> **Note:** `datasets/`, `pretrained/`, and `checkpoints/` are not included in this repository due to size (raw CSVs, precomputed Mol2Vec/ESM-C embeddings, ESM-2 contact maps, and model checkpoints). See [Data setup](#data-setup) below.

## Requirements

```bash
python >= 3.8
torch
torch_geometric
rdkit
pandas
numpy
scikit-learn
tqdm
```

Install with:

```bash
pip install -r requirements.txt
```

*(A `requirements.txt` with pinned versions will be added — see [TODO](#todo) below.)*

## Data setup

This project uses four public DTA benchmarks: **Davis**, **KIBA**, **Metz**, and **BindingDB**.

1. Download the raw drug/protein/affinity files for each dataset (see the original dataset papers cited in our manuscript).
2. Place them under `datasets/<name>/` following the structure:
   ```
   datasets/<name>/<name>_drugs.csv
   datasets/<name>/<name>_prots.csv
   datasets/<name>/data.csv
   ```
3. Generate the four evaluation splits (warm, unseen-drug, unseen-protein, unseen-pair) with:
   ```bash
   python script/setup_splits.py
   ```
4. Precompute pretrained embeddings (Mol2Vec, ESM-C, ESM-2 contact maps) using the generator scripts under `pretrained/` *(scripts referenced in this repo's history: `gen_chem_pretrain.py`, `gen_esmc_pretrain.py`, `gen_esm2_contactmap.py`, and the BindingDB-specific variants)*.

## Training

Train a separate model checkpoint for each generalisation setting (warm / unseen-drug / unseen-protein / unseen-pair), following the matched-split protocol described in the paper:

```bash
python script/train_phase1_dan2.py --split warm
python script/train_phase1_dan2.py --split unseen_drug
python script/train_phase1_dan2.py --split unseen_prot
python script/train_phase1_dan2.py --split unseen_pair
```

> Check `hyperparameter.py` for the exact flag names and defaults (data paths, batch size, learning rate, GRL lambda schedule, etc.) before running — confirm these match your local script signatures.

## Evaluation

**Honest (matched-split) evaluation** — the protocol used for all main results in the paper, where each checkpoint is tested only against its own split:

```bash
python script/test_honest.py
```

**Naive (single-checkpoint) evaluation** — reproduces the leakage analysis in the paper (Table II) by testing one checkpoint against every split's test set:

```bash
python script/test_multispilt.py
```

## Citation

If you use this code or the matched-split protocol, please cite:

```bibtex
@inproceedings{domaindta2026,
  title     = {DomainDTA: Rethinking Cold-Split Evaluation for Multi-Domain Drug-Target Affinity Prediction},
  author    = {Aljanabi, Qahtan Adnan and Deng, Ya and Huang, Zhijian and Zhang, Yuanpeng and Deng, Lei and Cai, Hongmin},
  year      = {2026}
}
```

*(Update with the final venue/BibTeX once published.)*

## License

This project is released under the [MIT License](LICENSE).

## TODO

- [ ] Add `requirements.txt` with pinned package versions
- [ ] Add instructions/links for downloading the four raw datasets
- [ ] Add instructions for running the `pretrained/gen_*.py` embedding generation scripts
- [ ] Confirm and document exact CLI arguments for `train_phase1_dan2.py`, `test_honest.py`, `test_multispilt.py`, `test_dan2_true_cold.py`
- [ ] Add attribution/license note in `kan.py` if adapted from the original [pykan](https://github.com/KindXiaoming/pykan) repository
