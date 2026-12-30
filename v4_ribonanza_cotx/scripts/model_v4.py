"""ThermoRNA v4 Neural Architecture: Ribonanza-Pretrained Multi-Temperature &
5'->3' Co-Transcriptional Pair-Biased Graph Transformer.

100% length-equivariant (no absolute positional embeddings; handles 51 nt EternaBench-CM,
107-206 nt OpenVaccine/Ribonanza, and 504-1,588+ nt PERSIST-seq full-length mRNAs).
Supports variable-length masked GPU batching with zero pad-token leakage, dual-stage
Ribonanza (2A3_MaP + DMS_MaP) pretraining + OpenVaccine-107 (5-assay) fine-tuning with
biophysical gauge-fixed structural accessibility factorization.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cotx_features import (
    build_local_assay_features,
    build_v4_node_features,
    build_v4_pair_tensors,
)


class MaskedMultiScaleConvStem(nn.Module):
    """Multi-scale 1D conv stem (k=3, 5, 7) with exact padding mask enforcement."""

    def __init__(self, in_dim: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        c_branch = d_model // 3
        c_rem = d_model - 2 * c_branch
        self.proj_in = nn.Linear(in_dim, d_model)
        self.conv3 = nn.Conv1d(d_model, c_branch, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(d_model, c_branch, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(d_model, c_rem, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.proj_in(x)
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1)
        xt = h.transpose(1, 2)
        c = torch.cat([self.conv3(xt), self.conv5(xt), self.conv7(xt)], dim=1).transpose(1, 2)
        out = self.norm(h + self.drop(F.gelu(c)))
        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1)
        return out


class MaskedGatedDilatedConvBlock(nn.Module):
    """Parallel gated dilated depthwise-separable Conv1D with exact padding masking."""

    def __init__(self, d_model: int, dilation: int = 1, dropout: float = 0.12) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Linear(d_model, 2 * d_model)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=d_model,
        )
        self.pw_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.norm(x)
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1)
        a, g = self.pw_in(h).chunk(2, dim=-1)
        if valid_mask is not None:
            a = a * valid_mask.unsqueeze(-1)
        c = self.dw_conv(a.transpose(1, 2)).transpose(1, 2)
        out = self.pw_out(F.gelu(c) * torch.sigmoid(g))
        y = x + self.drop(out)
        if valid_mask is not None:
            y = y * valid_mask.unsqueeze(-1)
        return y


class BoltzmannCoTxPairGraphBlock(nn.Module):
    """Multi-Temperature (+ Co-Transcriptional) Pair-Graph Conv + Pair-Biased Attention
    + Gated Dilated Conv1D + FFN block with exact length-masking.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 6,
        pair_dim: int = 10,
        dilation: int = 1,
        dropout: float = 0.12,
        n_bpp: int = 4,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_bpp = n_bpp

        # 1. Exact Boltzmann (+ Co-Tx) Pair Graph Message Passing
        self.gcn_projs = nn.ModuleList(
            [nn.Linear(d_model, d_model, bias=False) for _ in range(n_bpp)]
        )
        self.gcn_out = nn.Linear(d_model, d_model)
        self.gcn_norm = nn.LayerNorm(d_model)

        # 2. Pair-Biased Multi-Head Structural Self-Attention
        self.attn_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.pair_bias = nn.Sequential(
            nn.Linear(pair_dim, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.attn_out = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        # 3. Gated Dilated Conv1D
        self.conv_block = MaskedGatedDilatedConvBlock(
            d_model, dilation=dilation, dropout=dropout
        )

        # 4. Feed-Forward Network
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        bpp: torch.Tensor,
        pair_feat: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = x.shape

        # 1. Pair Graph Message Passing across equilibrium (+ Co-Tx) BPP channels
        msg = torch.bmm(bpp[:, 0], self.gcn_projs[0](x))
        for ch in range(1, self.n_bpp):
            msg = msg + torch.bmm(bpp[:, ch], self.gcn_projs[ch](x))
        x = self.gcn_norm(x + self.attn_drop(F.gelu(self.gcn_out(msg))))
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1)

        # 2. Pair-Biased Multi-Head Attention
        h = self.attn_norm(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        bias = self.pair_bias(pair_feat).permute(0, 3, 1, 2)
        logits = logits + bias
        if valid_mask is not None:
            key_mask = valid_mask[:, None, None, :]  # (B, 1, 1, L)
            logits = logits.masked_fill(key_mask < 0.5, -1e4)
        attn = F.softmax(logits, dim=-1)
        attn = self.attn_drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        x = x + self.attn_drop(self.attn_out(ctx))
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1)

        # 3. Gated Dilated Conv1D
        x = self.conv_block(x, valid_mask)

        # 4. FFN
        x = x + self.ffn(self.ffn_norm(x))
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1)
        return x


class ThermoRNAv4Net(nn.Module):
    """ThermoRNA v4 Dual-Stage Pretrained + Fine-Tuned Biophysical Graph Transformer.

    - Stage 1 (Ribonanza pretraining): predicts `(2A3_MaP, DMS_MaP)` via `head_rib`.
    - Stage 2 (OpenVaccine fine-tuning): predicts 5 OpenVaccine assays (`reactivity 1M7`,
      `deg_Mg_pH10`, `deg_Mg_50C`, `deg_pH10`, `deg_50C`) via `head_ov` + gauge-fixed
      factorized structural accessibility head `struct_head`, with optional Ribonanza
      replay through `head_rib` to preserve large-scale 3D/pseudoknot representations.
    """

    def __init__(
        self,
        in_dim: int = 120,
        loc_dim: int = 77,
        d_model: int = 192,
        n_layers: int = 6,
        n_heads: int = 6,
        pair_dim: int = 10,
        n_bpp: int = 4,
        out_dim_ov: int = 5,
        out_dim_rib: int = 2,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.loc_dim = loc_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.pair_dim = pair_dim
        self.n_bpp = n_bpp
        self.out_dim_ov = out_dim_ov
        self.out_dim_rib = out_dim_rib

        self.stem = MaskedMultiScaleConvStem(in_dim, d_model, dropout=dropout)
        dilations = [1, 2, 4, 8, 2, 1]
        self.blocks = nn.ModuleList(
            [
                BoltzmannCoTxPairGraphBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    pair_dim=pair_dim,
                    dilation=dilations[i % len(dilations)],
                    dropout=dropout,
                    n_bpp=n_bpp,
                )
                for i in range(n_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(d_model)

        # Stage-1 Ribonanza chemical mapping head: [2A3_MaP, DMS_MaP]
        self.head_rib = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, out_dim_rib),
        )

        # Stage-2 OpenVaccine 5-assay head: [reactivity(1M7), deg_Mg_pH10, deg_Mg_50C, deg_pH10, deg_50C]
        self.head_ov = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, out_dim_ov),
        )

        # Biophysically factorized universal structural accessibility readout (v3 heritage)
        self.struct_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 1),
        )
        nn.init.zeros_(self.struct_head[3].weight)
        nn.init.zeros_(self.struct_head[3].bias)

        self.assay_local = nn.Sequential(
            nn.Linear(loc_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, out_dim_ov * 2),
        )

    def encode_trunk(
        self,
        x: torch.Tensor,
        bpp: torch.Tensor,
        pair_feat: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.stem(x, valid_mask)
        for blk in self.blocks:
            h = blk(h, bpp, pair_feat, valid_mask)
        hn = self.norm_out(h)
        if valid_mask is not None:
            hn = hn * valid_mask.unsqueeze(-1)
        return hn

    def forward_ribonanza(
        self,
        x: torch.Tensor,
        bpp: torch.Tensor,
        pair_feat: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hn = self.encode_trunk(x, bpp, pair_feat, valid_mask)
        return self.head_rib(hn)

    def forward_openvaccine(
        self,
        x: torch.Tensor,
        bpp: torch.Tensor,
        pair_feat: torch.Tensor,
        p_prior: torch.Tensor,
        local_chem: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hn = self.encode_trunk(x, bpp, pair_feat, valid_mask)
        y_ov = self.head_ov(hn)
        y_rib = self.head_rib(hn)

        delta = self.struct_head(hn.detach()).squeeze(-1)
        p_clamped = p_prior.clamp(1e-5, 1.0 - 1e-5)
        logit_prior = torch.log(p_clamped / (1.0 - p_clamped))
        access = torch.sigmoid(logit_prior + delta)

        ab = self.assay_local(local_chem)
        scale = F.softplus(ab[:, :, : self.out_dim_ov])
        bias = ab[:, :, self.out_dim_ov :]
        y_fact = access.unsqueeze(-1) * scale + bias
        return y_ov, y_fact, access, delta, y_rib


def biophysical_gauge_loss(
    delta: torch.Tensor,
    dinuc3: torch.Tensor,
    dinuc5: torch.Tensor,
    loop5: torch.Tensor,
    lag_diff: torch.Tensor,
) -> torch.Tensor:
    """Enforce zero conditional mean of structural residual `delta` across assay-bias axes."""
    df = delta.reshape(-1)
    oh3 = F.one_hot(dinuc3.reshape(-1), 16).float()
    m3 = (oh3.T @ df) / oh3.sum(dim=0).clamp(min=1.0)
    oh5 = F.one_hot(dinuc5.reshape(-1), 16).float()
    m5 = (oh5.T @ df) / oh5.sum(dim=0).clamp(min=1.0)
    lpf = loop5.reshape(-1, 5)
    mlp = (lpf.T @ df) / lpf.sum(dim=0).clamp(min=1.0)
    cov_lag = torch.mean(df * lag_diff.reshape(-1))
    return torch.mean(m3 ** 2) + torch.mean(m5 ** 2) + torch.mean(mlp ** 2) + 2.0 * (cov_lag ** 2)


def predict_v4_sliding_window(
    models_and_stats: List[Tuple[ThermoRNAv4Net, np.ndarray, np.ndarray]],
    seq: str,
    thermo: np.ndarray,
    bpp_24: list,
    bpp_37: list,
    bpp_50: list,
    cotx: Optional[np.ndarray],
    bpp_cotx: Optional[list],
    use_cotx: bool,
    device: torch.device,
    max_chunk: int = 450,
    stride: int = 250,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arbitrary-length sliding-window zero-shot inference returning `(y_ov, y_rib, access)`."""
    L = len(seq)
    node_full = build_v4_node_features(seq, thermo, cotx=cotx, use_cotx=use_cotx)
    loc_full = build_local_assay_features(seq, thermo)[4]

    def _run_win(s0: int, s1: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        wlen = s1 - s0
        sub_node = node_full[s0:s1]
        sub_b24 = [(i - s0, j - s0, p) for (i, j, p) in bpp_24 if s0 <= i < s1 and s0 <= j < s1]
        sub_b37 = [(i - s0, j - s0, p) for (i, j, p) in bpp_37 if s0 <= i < s1 and s0 <= j < s1]
        sub_b50 = [(i - s0, j - s0, p) for (i, j, p) in bpp_50 if s0 <= i < s1 and s0 <= j < s1]
        sub_bcx = (
            [(i - s0, j - s0, p) for (i, j, p) in bpp_cotx if s0 <= i < s1 and s0 <= j < s1]
            if (use_cotx and bpp_cotx is not None)
            else None
        )
        bpp, pf = build_v4_pair_tensors(
            wlen, sub_b24, sub_b37, sub_b50, bpp_cotx=sub_bcx, use_cotx=use_cotx
        )
        bt = torch.from_numpy(bpp[None]).to(device)
        pt = torch.from_numpy(pf[None]).to(device)
        p50t = torch.from_numpy(thermo[s0:s1, 24][None].astype(np.float32)).to(device)
        loct = torch.from_numpy(loc_full[s0:s1][None]).to(device)

        ov_acc = np.zeros((wlen, 5), dtype=np.float64)
        rib_acc = np.zeros((wlen, 2), dtype=np.float64)
        acc_acc = np.zeros((wlen,), dtype=np.float64)
        with torch.no_grad():
            for m, mean, std in models_and_stats:
                xn = ((sub_node - mean[None, :]) / std[None, :]).astype(np.float32)
                xt = torch.from_numpy(xn[None]).to(device)
                y_ov, _, access, _, y_rib = m.forward_openvaccine(xt, bt, pt, p50t, loct)
                ov_acc += y_ov[0].float().cpu().numpy() / len(models_and_stats)
                rib_acc += y_rib[0].float().cpu().numpy() / len(models_and_stats)
                acc_acc += access[0].float().cpu().numpy() / len(models_and_stats)
        return (
            ov_acc.astype(np.float32),
            rib_acc.astype(np.float32),
            acc_acc.astype(np.float32),
        )

    if L <= max_chunk:
        return _run_win(0, L)

    ov_sum = np.zeros((L, 5), dtype=np.float64)
    rib_sum = np.zeros((L, 2), dtype=np.float64)
    acc_sum = np.zeros((L,), dtype=np.float64)
    wt_sum = np.zeros((L,), dtype=np.float64)

    starts = list(range(0, max(1, L - max_chunk + 1), stride))
    if starts[-1] + max_chunk < L:
        starts.append(L - max_chunk)

    for s0 in starts:
        s1 = min(L, s0 + max_chunk)
        w = s1 - s0
        yo, yr, ac = _run_win(s0, s1)
        wgt = np.ones(w, dtype=np.float64)
        edge = min(50, w // 4)
        if s0 > 0:
            wgt[:edge] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.05, 1.0, edge)))
        if s1 < L:
            wgt[-edge:] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(1.0, 0.05, edge)))
        ov_sum[s0:s1] += yo * wgt[:, None]
        rib_sum[s0:s1] += yr * wgt[:, None]
        acc_sum[s0:s1] += ac * wgt
        wt_sum[s0:s1] += wgt

    denom = np.maximum(wt_sum, 1e-8)
    return (
        (ov_sum / denom[:, None]).astype(np.float32),
        (rib_sum / denom[:, None]).astype(np.float32),
        (acc_sum / denom).astype(np.float32),
    )


def infer_v4_varlen_batched(
    models_and_stats: List[Tuple[ThermoRNAv4Net, np.ndarray, np.ndarray]],
    seqs: List[str],
    feat_dict: Dict[str, object],
    use_cotx: bool,
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Fast length-bucketed zero-shot inference for short/medium variable-length RNAs."""
    by_len: Dict[int, List[int]] = {}
    for i, s in enumerate(seqs):
        by_len.setdefault(len(s), []).append(i)

    n = len(seqs)
    ov_out: List[Optional[np.ndarray]] = [None] * n
    rib_out: List[Optional[np.ndarray]] = [None] * n
    acc_out: List[Optional[np.ndarray]] = [None] * n

    thermo_all = feat_dict["thermo"]
    b24_all = feat_dict["bpp_24"]
    b37_all = feat_dict["bpp_37"]
    b50_all = feat_dict["bpp_50"]
    cotx_all = feat_dict["cotx"]
    bcx_all = feat_dict["bpp_cotx"]

    with torch.no_grad():
        for L, idxs in by_len.items():
            for s0 in range(0, len(idxs), batch_size):
                bi = idxs[s0 : s0 + batch_size]
                nodes = np.stack(
                    [
                        build_v4_node_features(
                            seqs[i], thermo_all[i], cotx=cotx_all[i], use_cotx=use_cotx
                        )
                        for i in bi
                    ],
                    axis=0,
                )
                bs, ps, locs = [], [], []
                for i in bi:
                    b, pf = build_v4_pair_tensors(
                        L,
                        b24_all[i],
                        b37_all[i],
                        b50_all[i],
                        bpp_cotx=bcx_all[i],
                        use_cotx=use_cotx,
                    )
                    bs.append(b)
                    ps.append(pf)
                    locs.append(build_local_assay_features(seqs[i], thermo_all[i])[4])
                bt = torch.from_numpy(np.stack(bs, axis=0)).to(device)
                pt = torch.from_numpy(np.stack(ps, axis=0)).to(device)
                p50t = torch.from_numpy(
                    np.stack([thermo_all[i][:, 24] for i in bi], axis=0).astype(np.float32)
                ).to(device)
                loct = torch.from_numpy(np.stack(locs, axis=0)).to(device)

                ov_acc = np.zeros((len(bi), L, 5), dtype=np.float64)
                rib_acc = np.zeros((len(bi), L, 2), dtype=np.float64)
                acc_acc = np.zeros((len(bi), L), dtype=np.float64)

                for m, mean, std in models_and_stats:
                    xn = ((nodes - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
                    yo, _, ac, _, yr = m.forward_openvaccine(
                        torch.from_numpy(xn).to(device), bt, pt, p50t, loct
                    )
                    ov_acc += yo.float().cpu().numpy() / len(models_and_stats)
                    rib_acc += yr.float().cpu().numpy() / len(models_and_stats)
                    acc_acc += ac.float().cpu().numpy() / len(models_and_stats)

                for k, i in enumerate(bi):
                    ov_out[i] = ov_acc[k].astype(np.float32)
                    rib_out[i] = rib_acc[k].astype(np.float32)
                    acc_out[i] = acc_acc[k].astype(np.float32)

    return ov_out, rib_out, acc_out  # type: ignore[return-value]
