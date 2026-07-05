# MyDataset.py — optimised for Domains_DTA
# Key fix: pre-cache drug/protein graphs at dataset load time
# instead of rebuilding them every batch

import torch
import os.path as osp
from torch.utils.data import Dataset
from rdkit import Chem
import numpy as np
from torch_geometric.data import Data, Batch
import networkx as nx
from rdkit import RDConfig
from rdkit.Chem import ChemicalFeatures
from tqdm import tqdm

fdef_name = osp.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
chem_feature_factory = ChemicalFeatures.BuildFeatureFactory(fdef_name)

# ── column detection ─────────────────────────────────────────────────────────
DRUG_KEY_COLS   = ['drug_key', 'drug_id', 'compound_iso_smiles']
DRUG_SMILES_COLS= ['compound_iso_smiles', 'drug_seq', 'smiles']
PROT_KEY_COLS   = ['target_key', 'prot_id', 'protein_key', 'target_sequence']
PROT_SEQ_COLS   = ['target_sequence', 'prot_seq', 'sequence']
PAIR_DRUG_COLS  = ['drug_key', 'drug_id', 'compound_iso_smiles']
PAIR_PROT_COLS  = ['target_key', 'prot_id', 'protein_key', 'target_smiles', 'target_sequence']

def _detect(df, candidates):
    for c in candidates:
        if c in df.columns: return c
    raise ValueError(f'Cannot find column. Tried: {candidates}. Got: {list(df.columns)}')

def _detect_series(series, candidates):
    for c in candidates:
        if c in series.index: return c
    raise ValueError(f'Cannot find column in row. Tried: {candidates}. Got: {list(series.index)}')

# ── padding ──────────────────────────────────────────────────────────────────
def matrix_pad_drug(arr, max_len):
    dim, length = arr.shape[-1], arr.shape[0]
    if length < max_len:
        new_arr  = torch.zeros((max_len, dim), dtype=torch.float32)
        vec_mask = torch.zeros(max_len, dtype=torch.float32)
        new_arr[:length] = arr
        vec_mask[:length] = 1
    else:
        new_arr  = arr[:max_len]
        vec_mask = torch.ones(max_len, dtype=torch.float32)
    return new_arr, vec_mask

def matrix_pad_prot(arr, max_len):
    dim, length = arr.shape[-1], arr.shape[0]
    if length < max_len:
        new_arr  = torch.zeros((max_len, dim), dtype=torch.float32)
        vec_mask = torch.zeros(max_len, dtype=torch.float32)
        new_arr[:length] = torch.from_numpy(arr)
        vec_mask[:length] = 1
    else:
        new_arr  = torch.from_numpy(arr[:max_len])
        vec_mask = torch.ones(max_len, dtype=torch.float32)
    return new_arr, vec_mask

# ── graph builders ───────────────────────────────────────────────────────────
def get_nodes(g):
    feat = []
    for n, d in g.nodes(data=True):
        h_t  = [int(d['a_type'] == x) for x in
                ['C','N','O','S','F','Si','P','Cl','Br','Mg','Na','Ca','Fe','As',
                 'Al','I','B','V','K','Tl','Yb','Sb','Sn','Ag','Pd','Co','Se',
                 'Ti','Zn','H','Li','Ge','Cu','Au','Ni','Cd','In','Mn','Zr',
                 'Cr','Pt','Hg','Pb','X']]
        h_t += [d['a_num'], d['acceptor'], d['donor'], int(d['aromatic'])]
        h_t += [int(d['degree'] == x) for x in range(11)]
        h_t += [int(d['ImplicitValence'] == x) for x in range(11)]
        h_t += [int(d['num_h'] == x) for x in range(11)]
        h_t += [int(d['hybridization'] == x) for x in
                (Chem.rdchem.HybridizationType.SP,
                 Chem.rdchem.HybridizationType.SP2,
                 Chem.rdchem.HybridizationType.SP3)]
        h_t += [d['ExplicitValence'], d['FormalCharge'],
                d['NumExplicitHs'], d['NumRadicalElectrons']]
        feat.append((n, h_t))
    feat.sort(key=lambda x: x[0])
    return torch.FloatTensor([x[1] for x in feat])

def get_edges(g):
    e = {}
    for n1, n2, d in g.edges(data=True):
        e_t  = [int(d['b_type'] == x) for x in
                (Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
                 Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC)]
        e_t += [int(d['IsConjugated'] == False), int(d['IsConjugated'] == True)]
        e[(n1, n2)] = e_t
    return (torch.LongTensor(list(e.keys())).transpose(0, 1),
            torch.FloatTensor(list(e.values())))

def smile2graph(smile):
    mol   = Chem.MolFromSmiles(smile)
    feats = chem_feature_factory.GetFeaturesForMol(mol)
    g     = nx.DiGraph()
    for i in range(mol.GetNumAtoms()):
        a = mol.GetAtomWithIdx(i)
        g.add_node(i, a_type=a.GetSymbol(), a_num=a.GetAtomicNum(),
                   acceptor=0, donor=0, aromatic=a.GetIsAromatic(),
                   hybridization=a.GetHybridization(),
                   num_h=a.GetTotalNumHs(), degree=a.GetDegree(),
                   ExplicitValence=a.GetExplicitValence(),
                   FormalCharge=a.GetFormalCharge(),
                   ImplicitValence=a.GetImplicitValence(),
                   NumExplicitHs=a.GetNumExplicitHs(),
                   NumRadicalElectrons=a.GetNumRadicalElectrons())
    for feat in feats:
        key = 'donor' if feat.GetFamily() == 'Donor' else \
              'acceptor' if feat.GetFamily() == 'Acceptor' else None
        if key:
            for n in feat.GetAtomIds():
                g.nodes[n][key] = 1
    for i in range(mol.GetNumAtoms()):
        for j in range(mol.GetNumAtoms()):
            b = mol.GetBondBetweenAtoms(i, j)
            if b:
                g.add_edge(i, j, b_type=b.GetBondType(),
                           IsConjugated=int(b.GetIsConjugated()))
    node_attr = get_nodes(g)
    edge_index, edge_attr = get_edges(g)
    return Data(x=node_attr, edge_index=edge_index, edge_weight=edge_attr)

def prot2graph(distance_map, protein_features_esm):
    protein_features_esm = protein_features_esm[1:-1, :]
    target_size = protein_features_esm.shape[0]
    for i in range(target_size):
        distance_map[i, i] = 1
        if i + 1 < target_size:
            distance_map[i, i+1] = 1
    index_row, index_col = np.where(distance_map >= 0.5)
    edge_index = [[i, j] for i, j in zip(index_row, index_col)]
    edge_dist  = [distance_map[i, j] for i, j in zip(index_row, index_col)]
    return Data(x=torch.FloatTensor(protein_features_esm),
                edge_index=torch.LongTensor(edge_index).transpose(1, 0),
                edge_weight=torch.FloatTensor(edge_dist))

# ── pre-cache graphs ─────────────────────────────────────────────────────────
def build_drug_graph_cache(drug_df, mol2vec_dict, verbose=True):
    """Build drug graphs once at startup — avoids rebuilding every batch."""
    drug_key_col    = _detect(drug_df, DRUG_KEY_COLS)
    drug_smiles_col = _detect(drug_df, DRUG_SMILES_COLS)
    cache = {}
    it = tqdm(zip(drug_df[drug_key_col], drug_df[drug_smiles_col]),
              total=len(drug_df), desc='Caching drug graphs') if verbose else \
         zip(drug_df[drug_key_col], drug_df[drug_smiles_col])
    for drug_id, smile in it:
        drug_id = str(drug_id)
        try:
            cache[drug_id] = smile2graph(str(smile))
        except Exception:
            pass
    return cache

def build_prot_graph_cache(prot_df, protvec_dict, contact_map, verbose=True):
    """Build protein graphs once at startup — avoids rebuilding every batch."""
    prot_key_col = _detect(prot_df, PROT_KEY_COLS)
    prot_seq_col = _detect(prot_df, PROT_SEQ_COLS)
    cache = {}
    it = tqdm(zip(prot_df[prot_key_col], prot_df[prot_seq_col]),
              total=len(prot_df), desc='Caching prot graphs') if verbose else \
         zip(prot_df[prot_key_col], prot_df[prot_seq_col])
    for prot_id, seq in it:
        prot_id = str(prot_id)
        try:
            cmap = contact_map['contact_map'][prot_id]
            pmat = protvec_dict['mat_dict'][prot_id]
            cache[prot_id] = prot2graph(cmap, pmat)
        except Exception:
            pass
    return cache

def build_bindingdb_prot_graph_cache(prot_df, protvec_dict, contact_map, verbose=True):
    """bindingDB: protein key is the sequence string itself."""
    cache = {}
    seqs = prot_df['target_sequence'].dropna().unique()
    it   = tqdm(seqs, desc='Caching bindingDB prot graphs') if verbose else seqs
    for seq in it:
        key = str(seq)
        try:
            cmap = contact_map['contact_map'][key]
            pmat = protvec_dict['mat_dict'][key]
            cache[key] = prot2graph(cmap, pmat)
        except Exception:
            pass
    return cache

# ── collate fn ───────────────────────────────────────────────────────────────
def my_collate_fn(batch_data, device, hp, drug_df, prot_df,
                  mol2vec_dict, protvec_dict, contact_map,
                  drug_graph_cache=None, prot_graph_cache=None, isEsm=False):
    B           = len(batch_data)
    drug_max    = hp.drug_max_len
    protein_max = hp.prot_max_len
    mol2vec_dim = hp.mol2vec_dim
    protvec_dim = hp.protvec_dim

    drug_key_col    = _detect(drug_df, DRUG_KEY_COLS)
    drug_smiles_col = _detect(drug_df, DRUG_SMILES_COLS)
    prot_key_col    = _detect(prot_df, PROT_KEY_COLS)
    prot_seq_col    = _detect(prot_df, PROT_SEQ_COLS)

    first = batch_data[0]
    pair_drug_col = _detect_series(first, PAIR_DRUG_COLS)
    pair_prot_col = _detect_series(first, PAIR_PROT_COLS)

    if pair_prot_col in ('target_smiles', 'target_sequence'):
        prot_id_col = 'target_sequence'
    else:
        prot_id_col = pair_prot_col

    b_drug_mat  = torch.zeros((B, drug_max, mol2vec_dim),   dtype=torch.float32)
    b_prot_mat  = torch.zeros((B, protein_max, protvec_dim), dtype=torch.float32)
    b_drug_mask = torch.zeros((B, drug_max),    dtype=torch.float32)
    b_prot_mask = torch.zeros((B, protein_max), dtype=torch.float32)
    b_drug_vec  = torch.zeros((B, mol2vec_dim), dtype=torch.float32)
    b_prot_vec  = torch.zeros((B, protvec_dim), dtype=torch.float32)
    b_label     = torch.zeros(B, dtype=torch.float32)
    b_drug_graph, b_prot_graph = [], []

    for i, row in enumerate(batch_data):
        drug_id = str(row[pair_drug_col])
        prot_id = str(row[prot_id_col])
        label   = float(row['affinity']) if 'affinity' in row.index else float(row.iloc[4])

        drug_vec  = mol2vec_dict['vec_dict'][drug_id]
        prot_vec  = protvec_dict['vec_dict'][prot_id]
        drug_mat  = mol2vec_dict['mat_dict'][drug_id]
        prot_mat  = protvec_dict['mat_dict'][prot_id]

        drug_mat_pad, drug_mask = matrix_pad_drug(drug_mat, drug_max)
        prot_mat_pad, prot_mask = matrix_pad_prot(prot_mat, protein_max)

        # use cache if available — otherwise build on the fly
        if drug_graph_cache and drug_id in drug_graph_cache:
            b_drug_graph.append(drug_graph_cache[drug_id])
        else:
            smile = drug_df.loc[drug_df[drug_key_col] == row[pair_drug_col],
                                drug_smiles_col].iloc[0]
            b_drug_graph.append(smile2graph(str(smile)))

        if prot_graph_cache and prot_id in prot_graph_cache:
            b_prot_graph.append(prot_graph_cache[prot_id])
        else:
            cmap = contact_map['contact_map'][prot_id]
            b_prot_graph.append(prot2graph(cmap, prot_mat))

        b_drug_vec[i]  = drug_vec if torch.is_tensor(drug_vec) else torch.from_numpy(drug_vec)
        b_prot_vec[i]  = torch.from_numpy(prot_vec)
        b_drug_mat[i]  = drug_mat_pad
        b_drug_mask[i] = drug_mask
        b_prot_mat[i]  = prot_mat_pad
        b_prot_mask[i] = prot_mask
        b_label[i]     = label

    return (b_drug_vec, b_prot_vec, b_drug_mat, b_drug_mask,
            b_prot_mat, b_prot_mask,
            Batch.from_data_list(b_drug_graph),
            Batch.from_data_list(b_prot_graph),
            b_label)

class CustomDataSet(Dataset):
    def __init__(self, dataset, hp):
        self.hp      = hp
        self.dataset = dataset
    def __getitem__(self, index):
        return self.dataset.iloc[index]
    def __len__(self):
        return len(self.dataset)