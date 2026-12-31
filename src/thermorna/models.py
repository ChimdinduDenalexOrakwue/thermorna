"""Neural and Physics-Informed Graph-Attention architectures for mRNA degradation prediction.

Models (100% parallel GPU/MPS-friendly, zero sequential RNN sync bottlenecks, strictly
length-equivariant from 107 nt -> 130 nt -> 1,000+ nt):
  1. SeqOnlyConvTransformer: pure sequence deep baseline (no Turner-2004 physics).
  2. ThermoRNAHybridNet: Multi-Temperature Pair-Biased Graph Transformer + Gated Dilated Conv1D
     fusing exact Rust Turner-2004 7-state Boltzmann loop features and 2D multi-temp
     base-pair probability matrices P_ij(24C, 37C, 50C).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleConvStem(nn.Module):
    """Multi-scale 1D convolutional stem capturing local dinucleotide/trinucleotide/loop motifs."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        xt = h.transpose(1, 2)
        c = torch.cat([self.conv3(xt), self.conv5(xt), self.conv7(xt)], dim=1).transpose(1, 2)
        return self.norm(h + self.drop(F.gelu(c)))


class GatedDilatedConvBlock(nn.Module):
    """Fast GPU/MPS-parallel gated dilated 1D convolution block (replaces sequential GRU)."""

    def __init__(self, d_model: int, dilation: int = 1, dropout: float = 0.15) -> None:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        a, g = self.pw_in(h).chunk(2, dim=-1)
        c = self.dw_conv(a.transpose(1, 2)).transpose(1, 2)
        out = self.pw_out(F.gelu(c) * torch.sigmoid(g))
        return x + self.drop(out)


class BoltzmannPairGraphBlock(nn.Module):
    """Exact Boltzmann pair-weighted message passing + Pair-Biased Structural Self-Attention
    + Gated Dilated Conv1D block (fully length-equivariant & 100% parallel on MPS/CUDA/CPU).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 6,
        pair_dim: int = 7,
        dilation: int = 1,
        dropout: float = 0.15,
        n_temps: int = 3,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise AssertionError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_temps = n_temps

        # 1. Exact Boltzmann Pair Graph Convolution (1 temp for 37C-only ablation; 3 temps for 24C/37C/50C)
        self.gcn_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_temps)])
        self.gcn_out = nn.Linear(d_model, d_model)
        self.gcn_norm = nn.LayerNorm(d_model)

        # 2. Pair-Biased Multi-Head Structural Self-Attention (RibonanzaNet/Evoformer style)
        self.attn_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.pair_bias = nn.Sequential(
            nn.Linear(pair_dim, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.attn_out = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        # 3. Gated Dilated Conv1D for local phosphodiester & stem-loop context
        self.conv_block = GatedDilatedConvBlock(d_model, dilation=dilation, dropout=dropout)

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
        self, x: torch.Tensor, bpp: torch.Tensor, pair_feat: torch.Tensor
    ) -> torch.Tensor:
        B, L, D = x.shape

        # 1. Exact Boltzmann Pair Message Passing across `self.n_temps` temperature channels
        msg = torch.bmm(bpp[:, 0], self.gcn_projs[0](x))
        for t in range(1, self.n_temps):
            msg = msg + torch.bmm(bpp[:, t], self.gcn_projs[t](x))
        x = self.gcn_norm(x + self.attn_drop(F.gelu(self.gcn_out(msg))))

        # 2. Pair-Biased Structural Self-Attention
        h = self.attn_norm(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        bias = self.pair_bias(pair_feat).permute(0, 3, 1, 2)
        attn = F.softmax(logits + bias, dim=-1)
        attn = self.attn_drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        x = x + self.attn_drop(self.attn_out(ctx))

        # 3. Gated Dilated Conv1D
        x = self.conv_block(x)

        # 4. FFN
        x = x + self.ffn(self.ffn_norm(x))
        return x


class ThermoRNAHybridNet(nn.Module):
    """Flagship Physics-Informed Multi-Temperature Pair-Biased Graph Transformer."""

    def __init__(
        self,
        in_dim: int = 100,
        d_model: int = 144,
        n_layers: int = 4,
        n_heads: int = 6,
        pair_dim: int = 7,
        out_dim: int = 5,
        dropout: float = 0.15,
        n_temps: int = 3,
    ) -> None:
        super().__init__()
        self.stem = MultiScaleConvStem(in_dim, d_model, dropout=dropout)
        dilations = [1, 2, 4, 1][:n_layers]
        self.blocks = nn.ModuleList(
            [
                BoltzmannPairGraphBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    pair_dim=pair_dim,
                    dilation=dilations[i % len(dilations)],
                    dropout=dropout,
                    n_temps=n_temps,
                )
                for i in range(n_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, out_dim),
        )

    def forward(
        self, x: torch.Tensor, bpp: torch.Tensor, pair_feat: torch.Tensor
    ) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h, bpp, pair_feat)
        return self.head(h)


class ThermoRNAFactorizedNet(nn.Module):
    """Biophysically Factorized Multi-Temperature Pair-Biased Graph Transformer (v3).

    Explicitly disentangles universal structural accessibility from assay-specific chemistry
    on top of a shared 4-layer Multi-Temperature Boltzmann Pair-Biased Graph Transformer trunk:
      1. Full 5-target assay-calibrated head `y_full(i) = head(h_trunk_i)` trained end-to-end
         on OpenVaccine-107 (preserving full SHAPE / alkaline-hydrolysis fidelity with zero
         gradient interference from gauge constraints).
      2. Stop-gradient biophysically factorized structural accessibility head:
           `delta_struct(i) = struct_head(stop_grad(h_trunk_i))`
           `a_theta(i) = sigmoid(logit(clip(p_unp50(i), 1e-5, 1 - 1e-5)) + delta_struct(i))`
           `y_fact_k(i) = a_theta(i) * softplus(s_k(local_chem_i)) + b_k(local_chem_i)`
         trained jointly with exact conditional-mean orthogonality (`biophysical_gauge_loss`)
         across 3'/5'-dinucleotides, 5 unpaired loop contexts, and antisymmetric +/-1 neighbor
         lag contrast so assay-specific 1M7 RT-stop biases (`AU >> CG/CC`, `A >> C`, internal-loop
         rigidity, `+1` lag bleed) are absorbed cleanly into `s_k, b_k` rather than `a_theta`.
    """

    def __init__(
        self,
        in_dim: int = 100,
        loc_dim: int = 77,
        d_model: int = 144,
        n_layers: int = 4,
        n_heads: int = 6,
        pair_dim: int = 7,
        out_dim: int = 5,
        dropout: float = 0.15,
        n_temps: int = 3,
    ) -> None:
        super().__init__()
        self.stem = MultiScaleConvStem(in_dim, d_model, dropout=dropout)
        dilations = [1, 2, 4, 1][:n_layers]
        self.blocks = nn.ModuleList(
            [
                BoltzmannPairGraphBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    pair_dim=pair_dim,
                    dilation=dilations[i % len(dilations)],
                    dropout=dropout,
                    n_temps=n_temps,
                )
                for i in range(n_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, out_dim),
        )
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
            nn.Linear(64, out_dim * 2),
        )
        self.out_dim = out_dim

    def forward(
        self,
        x: torch.Tensor,
        bpp: torch.Tensor,
        pair_feat: torch.Tensor,
        p_prior: torch.Tensor,
        local_chem: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h, bpp, pair_feat)
        hn = self.norm_out(h)
        y_full = self.head(hn)

        # Stop-gradient biophysical factorization readout: extracts gauge-fixed structural
        # accessibility from the converged multi-temperature graph trunk without interfering
        # with main-task convergence.
        delta = self.struct_head(hn.detach()).squeeze(-1)
        p_clamped = p_prior.clamp(1e-5, 1.0 - 1e-5)
        logit_prior = torch.log(p_clamped / (1.0 - p_clamped))
        access = torch.sigmoid(logit_prior + delta)

        ab = self.assay_local(local_chem)
        scale = F.softplus(ab[:, :, : self.out_dim])
        bias = ab[:, :, self.out_dim :]
        y_fact = access.unsqueeze(-1) * scale + bias
        return y_full, y_fact, access, delta


def biophysical_gauge_loss(
    delta: torch.Tensor,
    dinuc3: torch.Tensor,
    dinuc5: torch.Tensor,
    loop5: torch.Tensor,
    lag_diff: torch.Tensor,
) -> torch.Tensor:
    """Enforce zero conditional mean of structural residual `delta` across 3'/5'-dinucleotides,
    unpaired loop states, and antisymmetric +/-1 neighbor lag contrast (strictly assay-debiased gauge).
    """
    df = delta.reshape(-1)
    oh3 = F.one_hot(dinuc3.reshape(-1), 16).float()
    m3 = (oh3.T @ df) / oh3.sum(dim=0).clamp(min=1.0)
    oh5 = F.one_hot(dinuc5.reshape(-1), 16).float()
    m5 = (oh5.T @ df) / oh5.sum(dim=0).clamp(min=1.0)
    lpf = loop5.reshape(-1, 5)
    mlp = (lpf.T @ df) / lpf.sum(dim=0).clamp(min=1.0)
    cov_lag = torch.mean(df * lag_diff.reshape(-1))
    return torch.mean(m3 ** 2) + torch.mean(m5 ** 2) + torch.mean(mlp ** 2) + 2.0 * (cov_lag ** 2)


class SeqOnlyBiGRUTransformer(nn.Module):
    """Pure sequence neural baseline (matched Conv+Transformer capacity, NO Turner-2004 physics)."""

    def __init__(
        self,
        in_dim: int = 36,
        d_model: int = 144,
        n_layers: int = 4,
        n_heads: int = 6,
        out_dim: int = 5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.stem = MultiScaleConvStem(in_dim, d_model, dropout=dropout)
        dilations = [1, 2, 4, 1][:n_layers]
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "attn_norm": nn.LayerNorm(d_model),
                        "attn": nn.MultiheadAttention(
                            d_model, n_heads, dropout=dropout, batch_first=True
                        ),
                        "conv": GatedDilatedConvBlock(
                            d_model, dilation=dilations[i % len(dilations)], dropout=dropout
                        ),
                        "ffn_norm": nn.LayerNorm(d_model),
                        "ffn": nn.Sequential(
                            nn.Linear(d_model, d_model * 2),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(d_model * 2, d_model),
                            nn.Dropout(dropout),
                        ),
                        "drop": nn.Dropout(dropout),
                    }
                )
            )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for layer in self.layers:
            hn = layer["attn_norm"](h)
            a_out, _ = layer["attn"](hn, hn, hn, need_weights=False)
            h = h + layer["drop"](a_out)
            h = layer["conv"](h)
            h = h + layer["ffn"](layer["ffn_norm"](h))
        return self.head(h)
