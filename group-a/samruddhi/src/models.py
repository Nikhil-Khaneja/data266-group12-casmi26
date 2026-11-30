"""Two-tower contrastive models: spectrum encoder + molecule (fingerprint) encoder."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_ADDUCT = 10
MZ_BINS = 1500     # 1 Da bins, 0-1500
NL_BINS = 500      # neutral-loss bins, 0-500 Da
NBITS = 2048


def unpack_fp(packed):
    """(B,256) uint8 packed bits (numpy big-endian order) -> (B,2048) float."""
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    return ((packed.unsqueeze(-1) >> shifts) & 1).reshape(packed.shape[0], -1).float()


def meta_features(adduct, prec, ce, is_tims):
    oh = F.one_hot(adduct.long(), N_ADDUCT).float()
    ce_ok = torch.isfinite(ce)
    ce_v = torch.where(ce_ok, ce / 100.0, torch.zeros_like(ce))
    return torch.cat([oh, (prec / 1000.0)[:, None], ce_v[:, None], (~ce_ok).float()[:, None],
                      is_tims.float()[:, None]], 1)


N_META = N_ADDUCT + 4


def bin_spectrum(mz, it, prec):
    """Peaks (B,K) -> sqrt-intensity histograms of fragment m/z and neutral losses."""
    B = mz.shape[0]
    w = it.float().sqrt()
    valid = mz > 0
    i_mz = mz.clamp(0, MZ_BINS - 1).long()
    x_mz = torch.zeros(B, MZ_BINS, device=mz.device).scatter_add_(1, i_mz, w * valid)
    nl = prec[:, None] - mz
    ok = valid & (nl > 0.5) & (nl < NL_BINS)
    i_nl = nl.clamp(0, NL_BINS - 1).long()
    x_nl = torch.zeros(B, NL_BINS, device=mz.device).scatter_add_(1, i_nl, w * ok)
    return torch.cat([x_mz, x_nl], 1)


def mlp(dims, drop):
    layers = []
    for a, b in zip(dims[:-2], dims[1:-1]):
        layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU(), nn.Dropout(drop)]
    layers.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*layers)


class SpecMLP(nn.Module):
    """Model A spectrum tower: binned spectrum + neutral losses + metadata -> MLP."""

    def __init__(self, dim=512, hidden=2048, drop=0.2):
        super().__init__()
        self.net = mlp([MZ_BINS + NL_BINS + N_META, hidden, hidden // 2, dim], drop)

    def forward(self, mz, it, adduct, prec, ce, is_tims):
        x = torch.cat([bin_spectrum(mz, it, prec), meta_features(adduct, prec, ce, is_tims)], 1)
        return self.net(x)


class MolMLP(nn.Module):
    def __init__(self, dim=512, hidden=2048, drop=0.2):
        super().__init__()
        self.net = mlp([NBITS, hidden, hidden // 2, dim], drop)

    def forward(self, fp_packed):
        return self.net(unpack_fp(fp_packed))


class TwoTower(nn.Module):
    def __init__(self, spec_enc, mol_enc):
        super().__init__()
        self.spec = spec_enc
        self.mol = mol_enc
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def encode_spec(self, *a):
        return F.normalize(self.spec(*a), dim=-1)

    def encode_mol(self, fp):
        return F.normalize(self.mol(fp), dim=-1)


def build(name):
    if name == "a":
        return TwoTower(SpecMLP(), MolMLP())
    raise ValueError(name)
