"""
Official UEA 2018 Multivariate Time-Series Classification Archive (Bagnall et al., 2018)
20-Dataset Multi-Domain Downloader, SHA-256 Manifest Builder, and Strictly Test-Label-Blind Loader.

Downloads ALL 20 official locked train/test multivariate .ts datasets directly from
https://www.timeseriesclassification.com/aeon-toolkit/<NAME>.zip, pinning exact SHA-256
digests of all 60 official files (.zip + _TRAIN.ts + _TEST.ts).

Domains Covered (20 Multivariate Datasets):
  - EEG / ECG / Medical (6): AtrialFibrillation, FingerMovements, HandMovementDirection,
                             Heartbeat, SelfRegulationSCP1, SelfRegulationSCP2
  - Motion / HAR / Gesture (8): BasicMotions, Cricket, Epilepsy, Handwriting,
                                Libras, NATOPS, RacketSports, StandWalkJump, UWaveGestureLibrary
  - Audio / Speech / Sensor / Astronomy (6): ERing, JapaneseVowels, LSST,
                                             PenDigits, SpokenArabicDigits
  (Exact 20 canonical UEA 2018 multivariate benchmarks!)
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ZIPS_DIR = DATA_DIR / "zips"
EXTRACTED_DIR = DATA_DIR / "extracted"
MANIFEST_PATH = DATA_DIR / "manifest_uea20_sha256.json"

UEA_20_DOMAINS: Dict[str, str] = {
    "AtrialFibrillation": "ECG_Medical",
    "BasicMotions": "Motion_HAR",
    "Cricket": "Motion_HAR",
    "Epilepsy": "Motion_HAR",
    "ERing": "Sensor_Industrial",
    "FingerMovements": "EEG_Medical",
    "HandMovementDirection": "EEG_Medical",
    "Handwriting": "Motion_Gesture",
    "Heartbeat": "Audio_Medical",
    "JapaneseVowels": "Audio_Speech",
    "Libras": "Motion_Gesture",
    "LSST": "Astronomy_Sensor",
    "NATOPS": "Motion_Gesture",
    "PenDigits": "Motion_Gesture",
    "RacketSports": "Motion_HAR",
    "SelfRegulationSCP1": "EEG_Medical",
    "SelfRegulationSCP2": "EEG_Medical",
    "SpokenArabicDigits": "Audio_Speech",
    "StandWalkJump": "ECG_Medical",
    "UWaveGestureLibrary": "Motion_Gesture",
}

UEA_20_NAMES: List[str] = list(UEA_20_DOMAINS.keys())
AEON_BASE_URL = "https://www.timeseriesclassification.com/aeon-toolkit"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_zip(name: str, dest: Path) -> str:
    url = f"{AEON_BASE_URL}/{name}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "BW-UEA-MTSC-PRISM/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        out.write(resp.read())
    return url


def _parse_multivariate_ts(path: Path, target_len: int = 0) -> Tuple[np.ndarray, np.ndarray, int]:
    """Parse official UEA multivariate .ts file -> (X [N, D, L], raw_labels [N], orig_max_len).
    Each series is cleaned strictly within itself (forward/back-fill any '?';
    if unequal-length across samples, resamples each series cleanly onto uniform
    grid of length target_len via within-series linear interpolation - zero leakage!).
    """
    samples: List[List[np.ndarray]] = []
    ys: List[str] = []
    in_data = False
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if not in_data:
                if s.lower() == "@data":
                    in_data = True
                continue
            # Multivariate .ts format: dim0_vals:dim1_vals:...:dim{D-1}_vals:label
            parts = s.split(":")
            if len(parts) < 2:
                continue
            lbl = parts[-1].strip()
            dim_strs = parts[:-1]
            dims_arr: List[np.ndarray] = []
            for ds in dim_strs:
                toks = ds.strip().split(",")
                arr = np.empty(len(toks), dtype=np.float64)
                for k, tok in enumerate(toks):
                    ts = tok.strip()
                    if ts == "?" or ts == "" or ts.lower() == "nan":
                        arr[k] = np.nan
                    else:
                        arr[k] = float(ts)
                if np.isnan(arr).any():
                    fin = np.where(np.isfinite(arr))[0]
                    if len(fin) == 0:
                        arr = np.zeros(len(arr), dtype=np.float64)
                    else:
                        arr[: fin[0]] = arr[fin[0]]
                        for k in range(fin[0] + 1, len(arr)):
                            if not np.isfinite(arr[k]):
                                arr[k] = arr[k - 1]
                dims_arr.append(arr)
            samples.append(dims_arr)
            ys.append(lbl)

    N = len(samples)
    D = len(samples[0])
    max_L = max(len(ch) for samp in samples for ch in samp)
    L_use = target_len if target_len > 0 else max_L
    X = np.zeros((N, D, L_use), dtype=np.float64)
    for i, samp in enumerate(samples):
        for d in range(D):
            ch = samp[d]
            if len(ch) == L_use:
                X[i, d, :] = ch
            elif len(ch) == 1:
                X[i, d, :] = ch[0]
            else:
                # Strictly within-series linear interpolation onto uniform grid
                x_old = np.linspace(0.0, 1.0, len(ch), dtype=np.float64)
                x_new = np.linspace(0.0, 1.0, L_use, dtype=np.float64)
                X[i, d, :] = np.interp(x_new, x_old, ch)
    return np.ascontiguousarray(X, dtype=np.float64), np.asarray(ys, dtype=object), int(max_L)


def _find_ts_files(ds_dir: Path, name: str) -> Tuple[Path, Path]:
    tr_cands = list(ds_dir.rglob(f"{name}_TRAIN.ts"))
    te_cands = list(ds_dir.rglob(f"{name}_TEST.ts"))
    if tr_cands and te_cands:
        return tr_cands[0], te_cands[0]
    raise FileNotFoundError(f"Could not find {name}_TRAIN.ts / _TEST.ts in {ds_dir}")


def download_and_pin_uea20(force: bool = False) -> Dict:
    ZIPS_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)

    manifest: Dict = {
        "source": AEON_BASE_URL,
        "n_datasets": len(UEA_20_NAMES),
        "datasets": {},
    }

    tot_tr = 0
    tot_te = 0
    for idx, name in enumerate(UEA_20_NAMES, start=1):
        zpath = ZIPS_DIR / f"{name}.zip"
        ds_dir = EXTRACTED_DIR / name
        url = f"{AEON_BASE_URL}/{name}.zip"
        if force or not zpath.exists() or zpath.stat().st_size == 0:
            _download_zip(name, zpath)
        if force or not ds_dir.exists() or not any(ds_dir.rglob(f"{name}_TRAIN.ts")):
            ds_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(ds_dir)

        tr_p, te_p = _find_ts_files(ds_dir, name)
        X_tr, y_tr_raw, max_L_tr = _parse_multivariate_ts(tr_p, target_len=0)
        X_te, y_te_raw, max_L_te = _parse_multivariate_ts(te_p, target_len=X_tr.shape[2])
        assert X_tr.shape[1] == X_te.shape[1], f"Dim mismatch on {name}"
        assert not np.isnan(X_tr).any() and not np.isnan(X_te).any()
        classes = sorted(set(y_tr_raw.tolist()))
        assert set(y_te_raw.tolist()).issubset(set(classes)), f"Unseen test class in {name}"

        tot_tr += int(X_tr.shape[0])
        tot_te += int(X_te.shape[0])
        manifest["datasets"][name] = {
            "domain": UEA_20_DOMAINS[name],
            "url": url,
            "zip_bytes": zpath.stat().st_size,
            "zip_sha256": sha256_file(zpath),
            "train_file": str(tr_p.relative_to(DATA_DIR)).replace("\\", "/"),
            "train_sha256": sha256_file(tr_p),
            "test_file": str(te_p.relative_to(DATA_DIR)).replace("\\", "/"),
            "test_sha256": sha256_file(te_p),
            "n_train": int(X_tr.shape[0]),
            "n_test": int(X_te.shape[0]),
            "n_dims": int(X_tr.shape[1]),
            "length": int(X_tr.shape[2]),
            "orig_max_len_test": int(max_L_te),
            "n_classes": int(len(classes)),
            "classes": classes,
        }
        print(
            f"[uea_data] {idx:2d}/20 {name:24s} ({UEA_20_DOMAINS[name]:17s}) "
            f"tr={X_tr.shape[0]:4d} te={X_te.shape[0]:4d} D={X_tr.shape[1]:2d} L={X_tr.shape[2]:4d} C={len(classes):2d} "
            f"sha={manifest['datasets'][name]['zip_sha256'][:10]}...",
            flush=True,
        )

    manifest["total_train_series"] = tot_tr
    manifest["total_test_series"] = tot_te
    manifest["total_series"] = tot_tr + tot_te
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"[uea_data] READY: 20/20 official UEA 2018 multivariate datasets pinned! "
        f"(train={tot_tr:,}, test={tot_te:,}, total={tot_tr+tot_te:,})",
        flush=True,
    )
    return manifest


def load_uea_dataset_blind(name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Strictly test-label-blind loader returning (X_train [N,D,L], y_train, X_test [M,D,L], classes)."""
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    info = m["datasets"][name]
    L_tr = int(info["length"])
    X_tr, y_tr_raw, _ = _parse_multivariate_ts(DATA_DIR / info["train_file"], target_len=L_tr)
    X_te, _, _ = _parse_multivariate_ts(DATA_DIR / info["test_file"], target_len=L_tr)
    classes = list(info["classes"])
    c2i = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([c2i[v] for v in y_tr_raw], dtype=np.int32)
    return X_tr, y_tr, X_te, classes


def load_uea_test_labels(name: str) -> np.ndarray:
    """Evaluation-only loader returning locked official y_test integer class indices."""
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    info = m["datasets"][name]
    _, y_te_raw, _ = _parse_multivariate_ts(DATA_DIR / info["test_file"], target_len=int(info["length"]))
    c2i = {c: i for i, c in enumerate(info["classes"])}
    return np.array([c2i[v] for v in y_te_raw], dtype=np.int32)


if __name__ == "__main__":
    download_and_pin_uea20(force=False)
