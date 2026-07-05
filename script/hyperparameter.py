# hyperparameter.py
# Updated for Domains_DTA multi-domain adversarial training

class HyperParameter:
    def __init__(self):
        # ── data paths ──
        self.data_root       = '../datasets'
        self.pretrained_root = '../pretrained'

        # single-dataset fallback (used by original train.py)
        self.dataset     = 'davis'
        self.running_set = 'unseen_drug'

        self.drugs_dir   = f'{self.data_root}/{self.dataset}/{self.dataset}_drugs.csv'
        self.prots_dir   = f'{self.data_root}/{self.dataset}/{self.dataset}_prots.csv'
        self.mol2vec_dir = f'{self.pretrained_root}/{self.dataset}/{self.dataset}_chem_pretrained.pkl'
        self.protvec_dir = f'{self.pretrained_root}/{self.dataset}/{self.dataset}_esmc_pretrain.pkl'
        self.contact_map = f'{self.pretrained_root}/{self.dataset}/{self.dataset}_esm2_contact_map.pkl'

        # ── model dims ──
        self.mol2vec_dim  = 384
        self.protvec_dim  = 1152
        self.drug_max_len = 220
        self.prot_max_len = 1200

        # ── training ──
        self.Learning_rate = 1e-4
        self.Epoch         = 200
        self.Batch_size    = 128
        self.max_patience  = 20
        self.dropout       = 0.2

        # ── Phase 1 DAN settings ──
        self.grl_max_lambda    = 1.0   # max GRL reversal strength
        self.domain_loss_weight = 0.1  # weight of domain adversarial loss
        # domain_loss_weight: start low (0.1) — encoder learns affinity first,
        # then GRL gradually forces domain invariance as lambda ramps up

        # ── hardware ──
        self.cuda = '0'

    def set_dataset(self, name):
        self.dataset     = name
        self.drugs_dir   = f'{self.data_root}/{name}/{name}_drugs.csv'
        self.prots_dir   = f'{self.data_root}/{name}/{name}_prots.csv'
        self.mol2vec_dir = f'{self.pretrained_root}/{name}/{name}_chem_pretrained.pkl'
        self.protvec_dir = f'{self.pretrained_root}/{name}/{name}_esmc_pretrain.pkl'
        self.contact_map = f'{self.pretrained_root}/{name}/{name}_esm2_contact_map.pkl'
