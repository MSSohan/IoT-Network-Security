"""
Known vs unknown device detection by similarity, with histogram.
Similarity = cosine similarity (%) between a window fingerprint and the nearest TRAINED device.
Known if similarity >= threshold (default 80). Unknown = every MAC the encoder was not trained on.

Usage:  python 07_known_unknown_hist.py --threshold 80
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from common import (embed, load_dataset, load_selected_features, to_matrix, train_encoder)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("output"))
    ap.add_argument("--threshold", type=float, default=80.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.dataset)
    cols = load_selected_features(df)
    known = df[(df.use_for_id == 1) & (df.is_holdout_device == 0)]
    tr, va, te = (known[known.split == s] for s in ("train", "val", "test"))
    unk = df[(df.is_attack_capture == 0) & ~df.device_mac.isin(tr.device_mac)]

    le = LabelEncoder().fit(tr.device_mac)
    ytr = le.transform(tr.device_mac)
    sc = StandardScaler().fit(to_matrix(tr, cols))
    X = lambda d: sc.transform(to_matrix(d, cols))
    enc = train_encoder(X(tr), ytr, len(le.classes_), seed=0)
    Etr = unit(embed(enc, X(tr)))
    proto = unit(np.stack([Etr[ytr == c].mean(0) for c in range(len(le.classes_))]))
    sim = lambda d: 100 * (unit(embed(enc, X(d))) @ proto.T).max(1)
    s_va, s_te, s_un = sim(va), sim(te), sim(unk)
    t = args.threshold

    plt.figure(figsize=(9, 5))
    bins = np.linspace(min(s_te.min(), s_un.min()), 100, 60)
    plt.hist(s_te, bins, alpha=0.6, density=True, label="Known (test)")
    plt.hist(s_un, bins, alpha=0.6, density=True, label="Unknown (not trained)")
    plt.axvline(t, color="black", ls="--", label=f"Threshold {t:g}%")
    plt.xlabel("Similarity to nearest trained device (%)")
    plt.ylabel("Density")
    plt.title("Known vs Unknown device detection")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out_dir / "known_unknown_hist.png", dpi=150)

    print("threshold | known accepted | unknown detected")
    for th in sorted({70, 80, 90, 95, t}):
        print(f"{th:8g}% | {(s_te >= th).mean():13.1%} | {(s_un < th).mean():15.1%}")
    print(f"Suggested (keeps 95% of known val windows): {np.percentile(s_va, 5):.1f}%")

    both = pd.concat([te.assign(sim=s_te, truth="known"), unk.assign(sim=s_un, truth="unknown")])
    dev = both.groupby(["truth", "device_mac", "device_name"]).sim.median().reset_index()
    dev["decision"] = np.where(dev.sim >= t, "known", "unknown")
    dev.to_csv(args.out_dir / "known_unknown_per_device.csv", index=False)
    print(dev.to_string(index=False))


if __name__ == "__main__":
    main()
