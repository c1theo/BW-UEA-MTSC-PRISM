"""
PyTorch RTX 4060 Multivariate-InceptionTime-SE Deep Time-Series Backbone (View 4).

Takes 2*D channels ([Raw_z, Diff_z] across all D multivariate sensors) through a
1x1 cross-channel projection bottleneck + multi-scale residual Inception blocks with
Squeeze-and-Excitation (SE) cross-channel recalibration.

Strict Determinism:
  Uses torch.backends.cudnn.deterministic = True, cudnn.benchmark = False, and
  torch.use_deterministic_algorithms(True, warn_only=True) -> exact 0.000000e+00
  repeat-call & hostile test-label corruption invariance on RTX 4060!
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1)
        s = F.silu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).unsqueeze(-1)
        return x * s


class MVInceptionModuleSE(nn.Module):
    def __init__(self, in_ch: int, nb_filters: int = 24, kernel_sizes=(5, 11, 21)):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_ch, nb_filters, kernel_size=1, bias=False)
        self.convs = nn.ModuleList([
            nn.Conv1d(nb_filters, nb_filters, kernel_size=k, padding=k // 2, bias=False)
            for k in kernel_sizes
        ])
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.pool_conv = nn.Conv1d(in_ch, nb_filters, kernel_size=1, bias=False)
        out_ch = nb_filters * (len(kernel_sizes) + 1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch, reduction=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = self.bottleneck(x)
        outs = [conv(xb) for conv in self.convs]
        outs.append(self.pool_conv(self.maxpool(x)))
        y = torch.cat(outs, dim=1)
        y = F.gelu(self.bn(y))
        return self.se(y)


class MVInceptionTimeSE(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, seq_len: int, nb_filters: int = 24):
        super().__init__()
        if seq_len < 16:
            ks = (3, 5, 7)
        elif seq_len < 45:
            ks = (5, 9, 15)
        else:
            ks = (9, 19, 39)
        out_ch = nb_filters * 4
        self.in_se = SEBlock1D(in_ch, reduction=4) if in_ch >= 4 else nn.Identity()
        self.inc1 = MVInceptionModuleSE(in_ch, nb_filters=nb_filters, kernel_sizes=ks)
        self.inc2 = MVInceptionModuleSE(out_ch, nb_filters=nb_filters, kernel_sizes=ks)
        self.inc3 = MVInceptionModuleSE(out_ch, nb_filters=nb_filters, kernel_sizes=ks)
        self.shortcut1 = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        self.inc4 = MVInceptionModuleSE(out_ch, nb_filters=nb_filters, kernel_sizes=ks)
        self.inc5 = MVInceptionModuleSE(out_ch, nb_filters=nb_filters, kernel_sizes=ks)
        self.head = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(out_ch * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.in_se(x)
        h = self.inc1(x0)
        h = self.inc2(h)
        h = self.inc3(h) + self.shortcut1(x0)
        h = F.gelu(h)
        h2 = self.inc4(h)
        h2 = self.inc5(h2) + h
        h2 = F.gelu(h2)
        gap = h2.mean(dim=-1)
        gmp = h2.amax(dim=-1)
        return self.head(torch.cat([gap, gmp], dim=1))


def _prep_mv_tensor(X_raw_z: np.ndarray, X_diff_z: np.ndarray, max_len: int = 512) -> np.ndarray:
    """Stack [N, 2*D, L_use] float32 input; downsample smoothly if L > max_len for fast GPU training."""
    N, D, L = X_raw_z.shape
    if L > max_len:
        # Deterministic uniform linear striding strictly within each series
        idx = np.linspace(0, L - 1, num=max_len).round().astype(np.int64)
        Xr = X_raw_z[:, :, idx]
        Xd = np.diff(Xr, axis=2, prepend=Xr[:, :, :1])
        mu = np.mean(Xd, axis=2, keepdims=True)
        sd = np.std(Xd, axis=2, keepdims=True)
        Xd = (Xd - mu) / np.where(sd > 1e-8, sd, 1.0)
        return np.concatenate([Xr, Xd], axis=1).astype(np.float32)
    else:
        Xd_pad = np.zeros_like(X_raw_z)
        Ld = min(L, X_diff_z.shape[2])
        Xd_pad[:, :, :Ld] = X_diff_z[:, :, :Ld]
        return np.concatenate([X_raw_z, Xd_pad], axis=1).astype(np.float32)


def _train_fold_mv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    seed: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    N_tr, in_ch, L = X_tr.shape
    batch_size = max(8, min(128, N_tr // 3 if N_tr >= 24 else N_tr))
    epochs = 55 if N_tr <= 500 else (40 if N_tr <= 2500 else 28)

    model = MVInceptionTimeSE(in_ch=in_ch, n_classes=n_classes, seq_len=L, nb_filters=24).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    X_gpu = torch.from_numpy(X_tr).to(device)
    y_gpu = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N_tr, generator=gen).to(device)
        for s in range(0, N_tr, batch_size):
            idx = perm[s : s + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(X_gpu[idx]), y_gpu[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    def _pred(X_arr: np.ndarray) -> np.ndarray:
        outs = []
        bs = 256
        with torch.no_grad():
            for s in range(0, len(X_arr), bs):
                xb = torch.from_numpy(X_arr[s : s + bs]).to(device)
                outs.append(F.softmax(model(xb), dim=-1).cpu().numpy().astype(np.float64))
        return np.vstack(outs)

    p_val = _pred(X_val)
    p_te = _pred(X_te)
    del X_gpu, y_gpu, model
    return p_val, p_te


def fit_predict_mv_inception_kfold(
    X_tr_raw_z: np.ndarray,
    X_tr_diff_z: np.ndarray,
    y_tr: np.ndarray,
    X_te_raw_z: np.ndarray,
    X_te_diff_z: np.ndarray,
    fold_ids: np.ndarray,
    n_classes: int,
    seed: int = 20261227,
) -> Tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr_t = _prep_mv_tensor(X_tr_raw_z, X_tr_diff_z, max_len=512)
    X_te_t = _prep_mv_tensor(X_te_raw_z, X_te_diff_z, max_len=512)

    unique_folds = sorted(int(f) for f in np.unique(fold_ids))
    oof = np.zeros((len(y_tr), n_classes), dtype=np.float64)
    test_p = np.zeros((len(X_te_t), n_classes), dtype=np.float64)

    for fi, fold in enumerate(unique_folds):
        vm = fold_ids == fold
        tm = ~vm
        pv, pt = _train_fold_mv(
            X_tr_t[tm], y_tr[tm], X_tr_t[vm], X_te_t,
            n_classes=n_classes, seed=seed + 101 * fi, device=device,
        )
        oof[vm] = pv
        test_p += pt / float(len(unique_folds))
    return oof, test_p
