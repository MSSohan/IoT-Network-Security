"""
Steps 4-5 (L1 Identity):
  4) Is this device unknown?  Mahalanobis distance on fingerprints, compared with an
     energy score and with the LightGBM baselines. The threshold is tuned on OTHER
     held-out devices (leave-one-holdout-device-out) instead of a fixed number.
  5) Add a new device.        Prototype enrollment: the mean fingerprint of a few
     minutes of traffic is stored in a registry. The encoder is NOT retrained.

Needs : output/dataset_windows.csv, (optional) output/selected_features.json from 03
Output: output/open_set_enroll.json / .md, output/device_registry.json, output/encoder.pt

Usage:
    python 04_open_set_enroll.py
    python 04_open_set_enroll.py --features all --seeds 3
"""
import argparse
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

from common import (Mahalanobis, embed, feature_cols, load_dataset,
                    load_selected_features, to_matrix, train_encoder)

warnings.filterwarnings("ignore")
TAU = 0.1                      # temperature of the contrastive loss, reused for the energy score
ENROLL_WINDOWS = [6, 12, 24, 60]   # 0.5, 1, 2, 5 minutes with 5 s windows


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-12)


def energy_score(E, means):
    """Energy of cosine-prototype logits. Higher = more likely unknown."""
    logits = unit(E) @ unit(means).T / TAU
    return -TAU * logsumexp(logits, axis=1)


def youden_threshold(neg, pos):
    """Threshold maximising TPR - FPR, where 'score > thr' means unknown."""
    cand = np.unique(np.r_[neg, pos])
    neg_s, pos_s = np.sort(neg), np.sort(pos)
    fpr = 1 - np.searchsorted(neg_s, cand, side="right") / len(neg_s)
    tpr = 1 - np.searchsorted(pos_s, cand, side="right") / len(pos_s)
    return float(cand[np.argmax(tpr - fpr)])


def run_seed(df, cols, seed, save=None):
    ident = df[df.use_for_id == 1]
    known = ident[ident.is_holdout_device == 0]
    unk = ident[ident.is_holdout_device == 1]
    le = LabelEncoder().fit(known.device_mac)
    K = len(le.classes_)
    tr, va, te = (known[known.split == s] for s in ("train", "val", "test"))
    ytr, yva, yte = (le.transform(d.device_mac) for d in (tr, va, te))

    sc = StandardScaler().fit(to_matrix(tr, cols))
    f = lambda d: sc.transform(to_matrix(d, cols))
    Xtr, Xva, Xte, Xun = f(tr), f(va), f(te), f(unk)

    enc = train_encoder(Xtr, ytr, K, seed=seed)
    Etr, Eva, Ete, Eun = (embed(enc, X) for X in (Xtr, Xva, Xte, Xun))

    # ------------------------------------------------------------ Step 4: scores
    mh = Mahalanobis().fit(Etr, ytr, K)
    means = mh.means
    clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=15,
                             min_child_samples=5, class_weight="balanced",
                             random_state=seed, n_jobs=1, verbose=-1).fit(Xtr, ytr)

    def scores(E, X):                       # every score: higher = more likely unknown
        return {"mahalanobis": mh.score(E),
                "energy_embedding": energy_score(E, means),
                "lgbm_maxprob": 1 - clf.predict_proba(X).max(1),
                "lgbm_energy": -logsumexp(clf.predict(X, raw_score=True), axis=1)}

    S_va, S_te, S_un = scores(Eva, Xva), scores(Ete, Xte), scores(Eun, Xun)
    unk_mac = unk.device_mac.to_numpy()
    holdouts = list(pd.unique(unk_mac))

    res = {"step4": {}}
    for name in S_va:
        y = np.r_[np.zeros(len(S_te[name])), np.ones(len(S_un[name]))]
        auroc = roc_auc_score(y, np.r_[S_te[name], S_un[name]])

        # (a) no unknown data needed: accept 95 % of known val windows
        thr95 = np.percentile(S_va[name], 95)
        # (b) leave-one-holdout-device-out Youden threshold
        tprs, fprs, per_dev = [], [], {}
        for h in holdouts:
            is_h = unk_mac == h
            thr = youden_threshold(S_va[name], S_un[name][~is_h])
            tpr, fpr = float((S_un[name][is_h] > thr).mean()), float((S_te[name] > thr).mean())
            tprs.append(tpr); fprs.append(fpr); per_dev[h] = tpr
        res["step4"][name] = {
            "auroc": float(auroc),
            "p95_thr_detect": float((S_un[name] > thr95).mean()),
            "p95_thr_known_reject": float((S_te[name] > thr95).mean()),
            "loo_thr_detect": float(np.mean(tprs)),
            "loo_thr_known_reject": float(np.mean(fprs)),
            "loo_thr_detect_per_device": per_dev}

    # ------------------------------------------------------------ Step 5: enrollment
    reg_known = means                                   # (K, 64)  mean fingerprints
    base_pred = (unit(Ete) @ unit(reg_known).T).argmax(1)
    res["step5"] = {"known_acc_12way": float((base_pred == yte).mean()), "by_enroll_windows": {}}
    name_of = dict(zip(df.device_mac, df.device_name))
    for n_enr in ENROLL_WINDOWS:
        protos, eval_E, eval_y, enrolled = [], [], [], []
        for j, h in enumerate(holdouts):
            rows = np.where(unk_mac == h)[0]
            rows = rows[np.argsort(unk.win_start.to_numpy()[rows])]
            if len(rows) < n_enr + 20:
                continue
            protos.append(Eun[rows[:n_enr]].mean(0))      # <- the enrollment step, no retraining
            eval_E.append(Eun[rows[n_enr + 1:]])          # one-window gap, then later traffic
            eval_y.append(np.full(len(rows) - n_enr - 1, K + len(protos) - 1))
            enrolled.append(h)
        reg = np.vstack([reg_known] + [p[None] for p in protos])
        new_E, new_y = np.vstack(eval_E), np.concatenate(eval_y)
        new_pred = (unit(new_E) @ unit(reg).T).argmax(1)
        new_acc = float((new_pred == new_y).mean())
        known_acc = float(((unit(Ete) @ unit(reg).T).argmax(1) == yte).mean())
        label_mac = list(le.classes_) + enrolled          # label -> MAC
        per_dev = {}
        for i, h in enumerate(enrolled):
            m = new_y == K + i
            wrong = new_pred[m][new_pred[m] != K + i]
            top = pd.Series(wrong).value_counts()
            per_dev[h] = {"acc": float((new_pred[m] == K + i).mean()),
                          "top_confused_with": (f"{label_mac[top.index[0]]} "
                                                f"({name_of.get(label_mac[top.index[0]], '?')})"
                                                if len(top) else "-"),
                          "top_confused_frac": float(top.iloc[0] / m.sum()) if len(top) else 0.0}
        # baseline: same procedure on the standardized features (no encoder), nearest mean by Euclid
        reg_raw = np.vstack([np.stack([Xtr[ytr == c].mean(0) for c in range(K)])] +
                            [Xun[np.where(unk_mac == h)[0][np.argsort(
                                unk.win_start.to_numpy()[unk_mac == h])][:n_enr]].mean(0)[None]
                             for h in enrolled])
        nearest = lambda A, R: ((A[:, None, :] - R[None, :, :]) ** 2).sum(-1).argmin(1)
        new_X = np.vstack([Xun[np.where(unk_mac == h)[0][np.argsort(
            unk.win_start.to_numpy()[unk_mac == h])][n_enr + 1:]] for h in enrolled])
        res["step5"]["by_enroll_windows"][n_enr] = {
            "minutes": n_enr * 5 / 60, "new_device_acc": new_acc,
            "known_acc_after_enroll": known_acc, "n_new_eval_windows": int(len(new_y)),
            "raw_new_device_acc": float((nearest(new_X, reg_raw) == new_y).mean()),
            "raw_known_acc_after_enroll": float((nearest(Xte, reg_raw) == yte).mean()),
            "per_device": per_dev}
        if save is not None and n_enr == 12:
            save.update(reg=reg, K=K, le=le, sc=sc, enc=enc, enrolled=enrolled,
                        name_of=name_of, thr={n: youden_threshold(S_va[n], S_un[n]) for n in S_va})
    return res


def flat(d, p=""):
    o = {}
    for k, v in d.items():
        if isinstance(v, dict):
            o.update(flat(v, f"{p}{k}|"))
        elif isinstance(v, (int, float)):          # text fields stay only in the per-seed runs
            o[f"{p}{k}"] = v
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("output"))
    ap.add_argument("--features", choices=["selected", "all"], default="selected")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    df = load_dataset(args.dataset)
    cols = load_selected_features(df) if args.features == "selected" else feature_cols(df)
    print(f"{len(cols)} features ({args.features})")

    save, runs = {}, []
    for s in range(args.seeds):
        print(f"--- seed {s} ---")
        runs.append(run_seed(df, cols, s, save if s == 0 else None))

    F = pd.DataFrame([flat(r) for r in runs])
    summ = {c: {"mean": float(F[c].mean()), "std": float(F[c].std(ddof=0))} for c in F.columns}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "open_set_enroll.json").write_text(
        json.dumps({"features": cols, "summary": summ, "runs": runs}, indent=2, default=float),
        encoding="utf-8")

    # registry (seed 0): known prototypes + the holdout devices enrolled from 12 windows (1 minute)
    reg, K, le = save["reg"], save["K"], save["le"]
    entries = [{"mac": m, "name": save["name_of"].get(m, m), "kind": "known",
                "prototype": reg[i].round(6).tolist()} for i, m in enumerate(le.classes_)]
    entries += [{"mac": m, "name": save["name_of"].get(m, m), "kind": "enrolled_1min",
                 "prototype": reg[K + i].round(6).tolist()} for i, m in enumerate(save["enrolled"])]
    (args.out_dir / "device_registry.json").write_text(json.dumps({
        "features": cols, "scaler_mean": save["sc"].mean_.tolist(),
        "scaler_scale": save["sc"].scale_.tolist(), "energy_tau": TAU,
        "thresholds_all_holdouts": save["thr"], "devices": entries}, indent=1), encoding="utf-8")
    torch.save(save["enc"].state_dict(), args.out_dir / "encoder.pt")

    g = lambda k: f"{summ[k]['mean']:.3f} ± {summ[k]['std']:.3f}"
    L = ["# Steps 4-5: Unknown-device detection and enrollment", "",
         f"- {len(cols)} features ({args.features}), {args.seeds} seeds (mean ± std)", "",
         "## Step 4: unknown detection, AUROC and detection at two thresholds", "",
         "Unknown = all windows of the 3 holdout devices. Known = test windows of the 12 known devices.",
         "'p95' = accept 95% of known val windows (needs no unknown data).",
         "'LOO' = Youden threshold tuned on the OTHER holdout devices, scored on the held-out one.", "",
         "| score | AUROC | p95: unknown detected | p95: known rejected | LOO: unknown detected | LOO: known rejected |",
         "|---|---|---|---|---|---|"]
    for n in ["mahalanobis", "energy_embedding", "lgbm_maxprob", "lgbm_energy"]:
        L.append(f"| {n} | {g(f'step4|{n}|auroc')} | {g(f'step4|{n}|p95_thr_detect')} | "
                 f"{g(f'step4|{n}|p95_thr_known_reject')} | {g(f'step4|{n}|loo_thr_detect')} | "
                 f"{g(f'step4|{n}|loo_thr_known_reject')} |")
    L += ["", "Per holdout device, Mahalanobis, LOO threshold (detection rate):", ""]
    for k in [k for k in summ if k.startswith("step4|mahalanobis|loo_thr_detect_per_device|")]:
        mac = k.split("|")[-1]
        L.append(f"- {mac} ({save['name_of'].get(mac, '?')}): {g(k)}")
    L += ["", "## Step 5: prototype enrollment (no retraining)", "",
          f"Known-device accuracy with the 12-device registry: {g('step5|known_acc_12way')}", "",
          "Fingerprint = contrastive encoder embedding. 'Raw' = same procedure on the standardized",
          "features without the encoder (diagnostic: is the encoder the bottleneck?).", "",
          "| enrollment traffic | new device (fingerprint) | known (fingerprint) | new device (raw) | known (raw) |",
          "|---|---|---|---|---|"]
    for n in ENROLL_WINDOWS:
        b = f"step5|by_enroll_windows|{n}|"
        L.append(f"| {n * 5 / 60:.1f} min ({n} windows) | {g(b + 'new_device_acc')} | "
                 f"{g(b + 'known_acc_after_enroll')} | {g(b + 'raw_new_device_acc')} | "
                 f"{g(b + 'raw_known_acc_after_enroll')} |")
    L += ["", "Per new device, enrolled from 12 windows (1 min); 'confused with' is from seed 0:", ""]
    for h, d in runs[0]["step5"]["by_enroll_windows"][12]["per_device"].items():
        a = summ[f"step5|by_enroll_windows|12|per_device|{h}|acc"]
        L.append(f"- {h} ({save['name_of'].get(h, '?')}): accuracy {a['mean']:.3f} ± {a['std']:.3f}; "
                 f"most often confused with {d['top_confused_with']} ({d['top_confused_frac']:.0%} of its windows)")
    (args.out_dir / "open_set_enroll.md").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
