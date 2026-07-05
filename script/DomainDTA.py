# model_dan2.py
# Multi-domain adversarial DTA model with GRL
# Builds on KANPM-DTA encoder, adds:
#   - Gradient Reversal Layer (GRL)
#   - Domain classifier (4 datasets)
#   - Per-dataset prediction heads
#   - Shared KAN fusion
#
# NEW (explicit interaction modeling):
#   - Graph encoders now return per-NODE embeddings (atoms / residues), not just
#     a pooled vector  -> "pool last, not first".
#   - DrugProteinInteraction module: bidirectional atom<->residue cross-attention
#     + an explicit bilinear N x M interaction map (the binding interface).
#   - Late-fusion path is preserved IN PARALLEL (coarse global signal).
#   - use_interaction=True/False  -> clean ablation toggle.
#   - get_interaction_map(...)    -> interpretability (which atom binds which residue).
#
# NOTE: this changes the fused-feature width (512 -> 768 when interaction is on),
#       so previous checkpoints (phase1_best.pth) will NOT load. Retrain from scratch.

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch_geometric.nn import GCNConv, GATConv, global_add_pool
from torch_geometric.utils import to_dense_batch
from torch.nn import Linear
from kan import KAN


# ── Gradient Reversal Layer ─────────────────────────────────────────────────

class GradientReversalFn(Function):
    """Reverses gradients during backward pass, scaled by lambda."""
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class GradientReversal(nn.Module):
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFn.apply(x, self.lambda_)

    def set_lambda(self, lambda_):
        self.lambda_ = lambda_


# ── small helpers ───────────────────────────────────────────────────────────

def masked_mean(x, mask):
    """Mean over the node dim ignoring padding.
       x: (B, N, D)   mask: (B, N) bool   ->  (B, D)"""
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


# ── Drug graph encoder ──────────────────────────────────────────────────────

class DrugGraphNet(nn.Module):
    def __init__(self, num_features=88, output_dim=128, dropout=0.2):
        super().__init__()
        dim = 128
        self.node_dim = dim          # per-atom embedding width (exposed)
        self.dropout = nn.Dropout(dropout)
        self.conv0 = GCNConv(num_features, dim)
        self.bn0   = nn.BatchNorm1d(dim)
        self.conv1 = GATConv(dim, dim);  self.bn1 = nn.BatchNorm1d(dim)
        self.conv2 = GATConv(dim, dim);  self.bn2 = nn.BatchNorm1d(dim)
        self.conv3 = GATConv(dim, dim);  self.bn3 = nn.BatchNorm1d(dim)
        self.conv4 = GATConv(dim, dim);  self.bn4 = nn.BatchNorm1d(dim)
        self.conv5 = GATConv(dim, dim);  self.bn5 = nn.BatchNorm1d(dim)
        self.fc    = Linear(dim, output_dim)

    def forward(self, data):
        x, ei, ew, batch = data.x, data.edge_index, data.edge_weight, data.batch
        x = F.relu(self.bn0(self.conv0(x, ei, ew.mean(dim=1))))
        x = F.relu(self.bn1(self.conv1(x, ei)))
        x = F.relu(self.bn2(self.conv2(x, ei)))
        x = F.relu(self.bn3(self.conv3(x, ei)))
        x = F.relu(self.bn4(self.conv4(x, ei)))
        x = F.relu(self.bn5(self.conv5(x, ei)))   # (total_atoms, dim)  per-atom
        node_emb = x
        pooled = global_add_pool(x, batch)
        pooled = F.dropout(F.relu(self.fc(pooled)), p=0.2, training=self.training)
        return pooled, node_emb, batch


# ── Protein graph encoder ───────────────────────────────────────────────────

class ProteinGraphNet(nn.Module):
    def __init__(self, num_features=1152, output_dim=128, dropout=0.2):
        super().__init__()
        dim = 256
        self.node_dim = dim          # per-residue embedding width (exposed)
        self.dropout = nn.Dropout(dropout)
        self.conv0 = GCNConv(num_features, dim)
        self.bn0   = nn.BatchNorm1d(dim)
        self.conv1 = GATConv(dim, dim);  self.bn1 = nn.BatchNorm1d(dim)
        self.conv2 = GATConv(dim, dim);  self.bn2 = nn.BatchNorm1d(dim)
        self.conv3 = GATConv(dim, dim);  self.bn3 = nn.BatchNorm1d(dim)
        self.conv4 = GATConv(dim, dim);  self.bn4 = nn.BatchNorm1d(dim)
        self.conv5 = GATConv(dim, dim);  self.bn5 = nn.BatchNorm1d(dim)
        self.fc    = Linear(dim, output_dim)

    def forward(self, data):
        x, ei, ew, batch = data.x, data.edge_index, data.edge_weight, data.batch
        x = F.relu(self.bn0(self.conv0(x, ei, ew)))
        x = F.relu(self.bn1(self.conv1(x, ei)))
        x = F.relu(self.bn2(self.conv2(x, ei)))
        x = F.relu(self.bn3(self.conv3(x, ei)))
        x = F.relu(self.bn4(self.conv4(x, ei)))
        x = F.relu(self.bn5(self.conv5(x, ei)))   # (total_residues, dim)  per-residue
        node_emb = x
        pooled = global_add_pool(x, batch)
        pooled = F.dropout(F.relu(self.fc(pooled)), p=0.2, training=self.training)
        return pooled, node_emb, batch


# ── Explicit drug–protein interaction (atom ↔ residue) ──────────────────────

class DrugProteinInteraction(nn.Module):
    """
    Models the binding INTERFACE directly instead of fusing two pooled vectors.

      atoms     A: (B, Na, drug_dim)   residues P: (B, Nr, prot_dim)
      project   -> Ah, Ph in common 'hidden' space
      bilinear  scores I = Ah W Ph^T   -> (B, Na, Nr)   == interaction map
      mask      out padded atom/residue positions
      atom->res softmax over residues  -> each atom attends to residues
      res->atom softmax over atoms     -> each residue attends to atoms
      pool      masked-mean each side  -> inter_d (B,out), inter_p (B,out)

    Returns the (detached) interaction map + pair mask for interpretability.
    """
    def __init__(self, drug_dim=128, prot_dim=256, hidden=128, out_dim=128):
        super().__init__()
        self.proj_d = nn.Linear(drug_dim, hidden)
        self.proj_p = nn.Linear(prot_dim, hidden)
        self.W      = nn.Parameter(torch.empty(hidden, hidden))
        nn.init.xavier_uniform_(self.W)
        self.scale  = hidden ** 0.5
        self.out_d  = nn.Linear(hidden, out_dim)
        self.out_p  = nn.Linear(hidden, out_dim)

    def forward(self, atom_emb, atom_batch, res_emb, res_batch):
        # densify PyG node tensors -> (B, N, D) + padding masks
        A, a_mask = to_dense_batch(atom_emb, atom_batch)   # (B, Na, dd), (B, Na)
        P, p_mask = to_dense_batch(res_emb,  res_batch)    # (B, Nr, dp), (B, Nr)

        Ah = self.proj_d(A)                                # (B, Na, h)
        Ph = self.proj_p(P)                                # (B, Nr, h)

        # explicit bilinear interaction map (the interface)
        scores = torch.matmul(torch.matmul(Ah, self.W),
                              Ph.transpose(1, 2)) / self.scale          # (B, Na, Nr)

        pair = a_mask.unsqueeze(2) & p_mask.unsqueeze(1)                 # (B, Na, Nr)
        neg  = torch.finfo(scores.dtype).min
        masked = scores.masked_fill(~pair, neg)

        # atom -> residue  (which residues each atom couples to)
        att_ar   = torch.nan_to_num(torch.softmax(masked, dim=2), nan=0.0)        # (B, Na, Nr)
        atom_ctx = torch.matmul(att_ar, Ph)                                       # (B, Na, h)

        # residue -> atom  (symmetric view)
        att_ra  = torch.nan_to_num(torch.softmax(masked.transpose(1, 2), dim=2), nan=0.0)  # (B, Nr, Na)
        res_ctx = torch.matmul(att_ra, Ah)                                        # (B, Nr, h)

        inter_d = self.out_d(masked_mean(atom_ctx, a_mask))   # (B, out)
        inter_p = self.out_p(masked_mean(res_ctx, p_mask))    # (B, out)

        # clean map (pads -> 0) for inspection / heatmaps
        imap = scores.masked_fill(~pair, 0.0).detach()        # (B, Na, Nr)
        return inter_d, inter_p, imap, pair


# ── Attention modules ───────────────────────────────────────────────────────

class LinearAttention(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=64, heads=8):
        super().__init__()
        self.heads = heads
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, heads)

    def forward(self, x, mask):
        att = self.fc2(torch.tanh(self.fc1(x))).transpose(1, 2)
        minus_inf = -9e15 * torch.ones_like(att)
        att = torch.softmax(torch.where(mask > 0.5, att, minus_inf), dim=-1)
        out = att @ x
        return out.sum(1) / self.heads


class GatedFusion(nn.Module):
    def __init__(self, v_dim=128, q_dim=128, out_dim=128):
        super().__init__()
        self.fv   = nn.Linear(v_dim, out_dim)
        self.fq   = nn.Linear(q_dim, out_dim)
        self.gate = nn.Linear(out_dim * 2, out_dim)

    def forward(self, v, q):
        v = torch.tanh(self.fv(v))
        q = torch.tanh(self.fq(q))
        g = torch.sigmoid(self.gate(torch.cat([v, q], dim=1)))
        return g * v + (1 - g) * q


# ── Domain classifier (sits behind GRL) ────────────────────────────────────

class DomainClassifier(nn.Module):
    """Predicts which dataset a sample came from (davis/kiba/metz/bindingDB)."""
    def __init__(self, input_dim=512, num_domains=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_domains),
        )

    def forward(self, x):
        return self.net(x)


# ── Per-dataset prediction heads ────────────────────────────────────────────

class AffinityHead(nn.Module):
    """KAN-based prediction head for one dataset."""
    def __init__(self, input_dim=512):
        super().__init__()
        self.kan = KAN([input_dim, 1024, 512, 1])

    def forward(self, x):
        return self.kan(x)


# ── Main MODEL ──────────────────────────────────────────────────────────────

DOMAIN_NAMES = ['davis', 'kiba', 'metz', 'bindingDB']

class DomainDTA(nn.Module):
    """
    Multi-domain adversarial DTA model with explicit interface modeling.

    Architecture:
        Drug branch:    DrugGraphNet (per-atom)    + Transformer + LinearAttention
        Protein branch: ProteinGraphNet (per-res)  + Transformer + LinearAttention
        Interaction:    DrugProteinInteraction  (atom<->residue cross-attn + N×M map)
        Cross-modal:    joint LinearAttention over [drug_seq + prot_seq]
        Fusion:         GatedFusion(drug_graph, prot_graph)

        Shared encoder output (use_interaction=True):
            [xd_attn, cross_attn, xp_attn, graph_feat, inter_d, inter_p] = 768d
        Shared encoder output (use_interaction=False, original late fusion):
            [xd_attn, cross_attn, xp_attn, graph_feat]                   = 512d

        GRL branch:     GradientReversal -> DomainClassifier (4 classes)
        Affinity heads: one AffinityHead (KAN) per dataset
    """

    def __init__(self, hp, device, num_domains=4, grl_lambda=1.0,
                 use_interaction=True):
        super().__init__()
        self.device          = device
        self.num_domains     = num_domains
        self.use_interaction = use_interaction

        mol2vec_dim  = hp.mol2vec_dim   # 384
        protvec_dim  = hp.protvec_dim   # 1152
        ff_dim       = 1024
        enc_heads    = 8
        enc_layers   = 3

        # ── drug branch ──
        self.drug_graph  = DrugGraphNet(num_features=88, output_dim=128)
        self.fc_drug_emb = nn.Linear(mol2vec_dim, 128)
        self.drug_enc    = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=128, nhead=enc_heads,
                                       dim_feedforward=ff_dim, batch_first=True),
            num_layers=enc_layers)
        self.drug_ln     = nn.LayerNorm(128)
        self.drug_attn   = LinearAttention(128, 64, 8)

        # ── protein branch ──
        self.prot_graph  = ProteinGraphNet(num_features=protvec_dim, output_dim=128)
        self.fc_prot_emb = nn.Linear(protvec_dim, 128)
        self.prot_enc    = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=128, nhead=enc_heads,
                                       dim_feedforward=ff_dim, batch_first=True),
            num_layers=enc_layers)
        self.prot_ln     = nn.LayerNorm(128)
        self.prot_attn   = LinearAttention(128, 64, 8)

        # ── cross-modal attention (sequence-level) ──
        self.cross_attn  = LinearAttention(128, 64, 8)

        # ── graph gated fusion (coarse global signal) ──
        self.graph_fusion = GatedFusion(128, 128, 128)

        # ── explicit interface module (atom ↔ residue) ──
        inter_out = 128
        if self.use_interaction:
            self.interaction = DrugProteinInteraction(
                drug_dim=self.drug_graph.node_dim,   # 128
                prot_dim=self.prot_graph.node_dim,   # 256
                hidden=128, out_dim=inter_out)

        # fused feature width depends on whether interaction is enabled
        self.fuse_dim = 512 + (2 * inter_out if self.use_interaction else 0)

        # ── GRL + domain classifier ──
        self.grl         = GradientReversal(lambda_=grl_lambda)
        self.domain_cls  = DomainClassifier(input_dim=self.fuse_dim,
                                            num_domains=num_domains)

        # ── per-dataset affinity heads ──
        self.aff_heads   = nn.ModuleDict({
            name: AffinityHead(input_dim=self.fuse_dim)
            for name in DOMAIN_NAMES
        })

        # interpretability buffers (filled on each encode)
        self.last_interaction_map = None
        self.last_pair_mask       = None

    def _make_mask(self, pad_mask, n_heads):
        """
        pad_mask: (B, T) float, 1=valid 0=pad  (from collate)
        returns:  (B, n_heads, T)
        """
        return pad_mask.unsqueeze(1).expand(-1, n_heads, -1)

    def encode(self, drug_mat, prot_mat, drug_graph, prot_graph,
            drug_mask=None, prot_mask=None):
        """Shared encoder -> fused representation (512d or 768d).
        drug_mask / prot_mask: (B, T) float from collate — use them if provided.
        """
        sg, atom_emb, atom_batch = self.drug_graph(drug_graph)
        pg, res_emb,  res_batch  = self.prot_graph(prot_graph)
        graph_feat = self.graph_fusion(sg, pg)

        xd = self.drug_enc(self.fc_drug_emb(drug_mat))
        xd = self.drug_ln(xd)
        if drug_mask is not None:
            # trim/pad mask to match actual seq dim
            T = xd.shape[1]
            dm = drug_mask[:, :T]
            if dm.shape[1] < T:
                dm = F.pad(dm, (0, T - dm.shape[1]))
        else:
            dm = torch.ones(xd.shape[0], xd.shape[1], device=xd.device)
        d_mask = self._make_mask(dm, 8)
        xd_attn = self.drug_attn(xd, d_mask)

        xp = self.prot_enc(self.fc_prot_emb(prot_mat))
        xp = self.prot_ln(xp)
        if prot_mask is not None:
            T = xp.shape[1]
            pm = prot_mask[:, :T]
            if pm.shape[1] < T:
                pm = F.pad(pm, (0, T - pm.shape[1]))
        else:
            pm = torch.ones(xp.shape[0], xp.shape[1], device=xp.device)
        p_mask = self._make_mask(pm, 8)
        xp_attn = self.prot_attn(xp, p_mask)

        cross      = torch.cat([xd, xp], dim=1)
        cross_mask = torch.cat([d_mask, p_mask], dim=-1)
        cross_attn = self.cross_attn(cross, cross_mask)

        parts = [xd_attn, cross_attn, xp_attn, graph_feat]

        if self.use_interaction:
            inter_d, inter_p, imap, pair = self.interaction(
                atom_emb, atom_batch, res_emb, res_batch)
            self.last_interaction_map = imap
            self.last_pair_mask       = pair
            parts += [inter_d, inter_p]

        return torch.cat(parts, dim=-1)
    
    def forward(self, drug_mat, prot_mat, drug_graph, prot_graph,
            domain_name, drug_mask=None, prot_mask=None,
            return_interaction=False):
        feat = self.encode(drug_mat, prot_mat, drug_graph, prot_graph,
                        drug_mask, prot_mask)
        affinity      = self.aff_heads[domain_name](feat)
        domain_logits = self.domain_cls(self.grl(feat))
        if return_interaction:
            return affinity, domain_logits, self.last_interaction_map, self.last_pair_mask
        return affinity, domain_logits

    @torch.no_grad()
    def get_interaction_map(self, drug_mat, prot_mat, drug_graph, prot_graph):
        """Interpretability: returns (B, Na, Nr) atom×residue scores + pad mask.
           Run on an UNWRAPPED model (not nn.DataParallel) for a single sample/batch."""
        if not self.use_interaction:
            raise RuntimeError("Model built with use_interaction=False — no interaction map.")
        was_training = self.training
        self.eval()
        _ = self.encode(drug_mat, prot_mat, drug_graph, prot_graph)
        if was_training:
            self.train()
        return self.last_interaction_map, self.last_pair_mask
