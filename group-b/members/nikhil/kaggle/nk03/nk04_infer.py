"""NK-04 inference: peak-set transformer, spectrum -> 2,048 Morgan bit logits. Single file, numpy + torch only, CPU or GPU.

    from nk04_infer import load_model, featurize, predict, mean_by_molecule
    model = load_model("nk04_s42.pt")                         # CPU, float32
    X = featurize(mz_lists, intensity_lists, precursor_mz, adducts, modes, collision_energies)
    L = predict_logits(model, X)                              # (n_spectra, 2048) LOGITS, sigmoid is the caller's job
    models = load_models([paths]); P = score_spectra(models, tk)  # notebook interface: list of PROBABILITY arrays, like _nk03_main.py
    keys, M = mean_by_molecule(P, molecule_ids)               # average over a molecule's spectra

mz_lists and intensity_lists: one numpy array (or list) per spectrum. collision_energies: list of arrays or None (collision_energy_ev).
Must stay equal to members/nikhil/nk04.py + features2.py (training). Notes that matter for equality:
  * the global features are rounded to float16 and the peak intensities to float16, as in the cached training arrays;
  * the precursor for the Fourier term is float32 and is not rounded; NaN inputs become 0;
  * the Fourier frequencies are read from the checkpoint (key "freq"), not recomputed;
  * the model was trained with bf16 autocast, inference here is float32 (checked: see docs/experiment_log.md).
"""
import numpy as np
import torch
import torch.nn as nn

K = 128  # strongest peaks kept per spectrum
FP_BITS = 2048
N_BINS = 1000  # only used for the size of the global part below
ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
N_GLOBAL = 1 + len(ADDUCTS) + 3  # precursor/1000, adducts, positive flag, CE/100, CE missing
DIM = 2 * K + N_GLOBAL + 1
WIDTH, DEPTH, HEADS, N_FREQ = 256, 4, 8, 64


def featurize(mzs, ints, precursor, adduct, mode, ce):
    """float32 (n, DIM): [m/z of the K strongest peaks, sqrt relative intensity, global features, precursor m/z], zero padded."""
    n = len(precursor)
    precursor = np.asarray(precursor, dtype=np.float64)
    X = np.zeros((n, DIM), np.float32)
    g = np.zeros((n, N_GLOBAL), np.float32)
    g[:, 0] = np.clip(np.nan_to_num(precursor, nan=0.0), 0, 2000) / 1000.0
    for j, a in enumerate(ADDUCTS):
        g[:, 1 + j] = np.asarray(adduct) == a
    g[:, 11] = np.asarray(mode) == "positive"
    m = np.array([np.nanmean(np.asarray(c, dtype=float)) if c is not None and len(c) else np.nan for c in ce], dtype=float)
    miss = ~np.isfinite(m)
    g[:, 12] = np.where(miss, 0.0, m / 100.0)
    g[:, 13] = miss
    X[:, 2 * K:2 * K + N_GLOBAL] = g.astype(np.float16).astype(np.float32)
    X[:, -1] = precursor.astype(np.float32)
    for i in range(n):
        x, y = np.asarray(mzs[i], dtype=np.float64), np.asarray(ints[i], dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(y) & (y > 0) & (x >= 0)
        x, y = x[ok], y[ok]
        top = np.argsort(-y, kind="stable")[:K]
        if len(top):
            X[i, :len(top)] = x[top].astype(np.float32)
            X[i, K:K + len(top)] = np.maximum(np.sqrt(y[top] / y[top][0]), 1e-3).astype(np.float16).astype(np.float32)
    return np.nan_to_num(X)


class PeakTransformer(nn.Module):
    """width, depth and the Fourier count are read from the checkpoint by load_model (256/4/64 = NK-04, 384/4/64 = NK-04b).
    The number of heads is not stored in a state dict: HEADS = 8 in both (nk04.py make_net never changes it); pass heads= otherwise."""
    def __init__(self, freq, width=WIDTH, depth=DEPTH, heads=HEADS):
        super().__init__()
        n_freq = len(freq)
        assert width % heads == 0, "width %d not divisible by %d heads" % (width, heads)
        self.register_buffer("freq", freq, persistent=False)
        self.peak = nn.Sequential(nn.Linear(4 * n_freq + 1, width), nn.GELU(), nn.Linear(width, width))
        self.glob = nn.Sequential(nn.Linear(N_GLOBAL + 2 * n_freq, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, 0.1, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, FP_BITS))

    def four(self, v):
        a = v.unsqueeze(-1) * self.freq
        return torch.cat([torch.sin(a), torch.cos(a)], -1)

    def forward(self, x):
        n_max = max(1, int((x[:, K:2 * K] > 0).sum(1).max()))
        mz, it = x[:, :n_max], x[:, K:K + n_max]
        g, prec = x[:, 2 * K:2 * K + N_GLOBAL], x[:, -1]
        fp = torch.cat([self.four(mz), self.four(prec.unsqueeze(1) - mz), it.unsqueeze(-1)], -1)
        fg = torch.cat([g, self.four(prec)], -1)
        h = torch.cat([self.glob(fg).unsqueeze(1), self.peak(fp)], 1)
        pad = torch.cat([torch.zeros(len(x), 1, dtype=torch.bool, device=x.device), it <= 0], 1)
        return self.out(self.enc(h, src_key_padding_mask=pad)[:, 0]).float()


def load_model(path, device="cpu", heads=HEADS):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    freq = sd.pop("freq")
    width = sd["peak.2.weight"].shape[0]
    depth = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("enc.layers."))
    assert sd["enc.layers.0.linear1.weight"].shape[0] == 4 * width, "feed-forward is not 4 x width"
    model = PeakTransformer(freq, width, depth, heads)
    model.load_state_dict(sd)
    return model.to(device).eval()


def predict_logits(model, X, bs=256):
    """(n, 2048) float32 logits."""
    out = []
    dev = next(model.parameters()).device
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(X[i:i + bs]).to(dev)).cpu().numpy())
    return np.concatenate(out)


def predict(model, X, bs=256):
    return 1.0 / (1.0 + np.exp(-predict_logits(model, X, bs)))


def load_models(paths, device="cpu"):
    return [load_model(p, device) for p in paths]


def table_inputs(tk):
    """pyarrow table (columns as in train/test parquet) -> X. Rows keep the order of tk."""
    to = lambda c: tk[c].to_numpy(zero_copy_only=False)  # noqa: E731
    return featurize(tk["ms2_mzs"].to_pylist(), tk["ms2_normalized_intensities"].to_pylist(), to("precursor_mz"), to("adduct"),
                     to("ionization_mode"), tk["collision_energy_ev"].to_pylist())


def spectra_logits(models, tk):
    X = table_inputs(tk)
    return [predict_logits(m, X) for m in models]


def score_spectra(models, tk):
    """Same contract as score_spectra in _nk03_main.py: list (one per model) of float32 PROBABILITIES, rows in the order of tk."""
    return [(1.0 / (1.0 + np.exp(-L.astype(np.float64)))).astype(np.float32) for L in spectra_logits(models, tk)]


def mean_by_molecule(P, molecule_ids):
    uk, inv = np.unique(np.asarray(molecule_ids), return_inverse=True)
    s = np.zeros((len(uk), P.shape[1]), dtype=np.float64)
    np.add.at(s, inv, P)
    return uk, (s / np.bincount(inv)[:, None]).astype(np.float32)
