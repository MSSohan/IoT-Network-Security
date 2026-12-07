"""
Step 1 (Prep): Select input features.
Method: Mutual information + SHAP ranking + ablation.

Task used for ranking : identify the known device (same setup as 02_train_models.py)
Selection data        : TRAIN for fitting, VAL for every decision. TEST is only
                        used once, at the very end, to report the final numbers.

Output (output/):
    feature_ranking.csv       MI, SHAP, combined rank for every feature
    selected_features.json    final feature set (read by 04 / 05)
    feature_selection.json    all ablation numbers
    feature_selection.md      readable summary

Usage:
    python 03_feature_selection.py
    python 03_feature_selection.py --tolerance 0.005 --seeds 3
"""
import argparse
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

from common import FEATURE_GROUPS, feature_cols, load_dataset, to_matrix

warnings.filterwarnings("ignore")


def fit_eval(Xtr, ytr, Xev, yev, seed):
    clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=15,
                             min_child_samples=5, class_weight="balanced",
                             random_state=seed, n_jobs=1, verbose=-1)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xev)
    return f1_score(yev, pred, average="macro"), accuracy_score(yev, pred)


def mean_score(cols, data, seeds, which):
    """Mean macro-F1 / accuracy over seeds on 'val' or 'test'."""
    Xtr, ytr, Xva, yva, Xte, yte = data
    Xev, yev = (Xva, yva) if which == "val" else (Xte, yte)
    r = [fit_eval(Xtr[cols], ytr, Xev[cols], yev, s) for s in range(seeds)]
    return float(np.mean([a for a, _ in r])), float(np.mean([b for _, b in r]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("output"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tolerance", type=float, default=0.005,
                    help="keep the smallest top-k whose val macro-F1 is within this of the best")
    args = ap.parse_args()

    df = load_dataset(args.dataset)
    cols = feature_cols(df)
    ident = df[(df.use_for_id == 1) & (df.is_holdout_device == 0)]
    le = LabelEncoder().fit(ident.device_mac)
    tr, va, te = (ident[ident.split == s] for s in ("train", "val", "test"))
    mk = lambda d: pd.DataFrame(to_matrix(d, cols), columns=cols)
    Xtr, Xva, Xte = mk(tr), mk(va), mk(te)
    ytr, yva, yte = (le.transform(d.device_mac) for d in (tr, va, te))
    data = (Xtr, ytr, Xva, yva, Xte, yte)
    print(f"{len(cols)} features, {len(le.classes_)} devices, "
          f"train/val/test = {len(tr)}/{len(va)}/{len(te)}")

    # ---------------------------------------------------------- 1) Mutual information
    mi = mutual_info_classif(Xtr, ytr, random_state=0)
    mi = pd.Series(mi, index=cols)

    # ---------------------------------------------------------- 2) SHAP (LightGBM + TreeExplainer)
    clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=15,
                             min_child_samples=5, class_weight="balanced",
                             random_state=0, n_jobs=1, verbose=-1).fit(Xtr, ytr)
    sample = Xtr.sample(min(1500, len(Xtr)), random_state=0)
    sv = shap.TreeExplainer(clf).shap_values(sample)
    # sv: list[class] of (n, f)  OR  array (n, f, class), depending on shap version
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    shap_imp = pd.Series(np.abs(sv).mean(axis=(0, 2)), index=cols)

    rank = pd.DataFrame({"mi": mi, "shap": shap_imp})
    rank["mi_rank"] = rank.mi.rank(ascending=False)
    rank["shap_rank"] = rank.shap.rank(ascending=False)
    rank["combined_rank"] = (rank.mi_rank + rank.shap_rank) / 2
    rank["group"] = [next((g for g, fs in FEATURE_GROUPS.items() if c in fs), "other")
                     for c in rank.index]
    rank = rank.sort_values("combined_rank")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rank.to_csv(args.out_dir / "feature_ranking.csv", index_label="feature")
    ordered = list(rank.index)

    # ---------------------------------------------------------- 3) Top-k curve (VAL)
    ks = sorted({3, 5, 8, 10, 12, 15, 20, 25, len(cols)})
    topk = {}
    for k in ks:
        f1, acc = mean_score(ordered[:k], data, args.seeds, "val")
        topk[k] = {"val_macro_f1": f1, "val_acc": acc}
        print(f"top-{k:2d}: val macro-F1 {f1:.4f}")
    best = max(v["val_macro_f1"] for v in topk.values())
    k_sel = min(k for k, v in topk.items() if v["val_macro_f1"] >= best - args.tolerance)
    selected = ordered[:k_sel]

    # ---------------------------------------------------------- 4) Group ablation (VAL)
    # Done on the FULL feature set so "drop one group" shows what each group adds.
    full_f1, _ = mean_score(cols, data, args.seeds, "val")
    ablation = {}
    for g, fs in FEATURE_GROUPS.items():
        fs = [f for f in fs if f in cols]
        rest = [c for c in cols if c not in fs]
        drop_f1, _ = mean_score(rest, data, args.seeds, "val")
        only_f1, _ = mean_score(fs, data, args.seeds, "val")
        ablation[g] = {"n_features": len(fs), "drop_group_val_f1": drop_f1,
                       "only_group_val_f1": only_f1, "drop_delta": drop_f1 - full_f1}
        print(f"group {g:12s} drop -> {drop_f1:.4f} (delta {drop_f1 - full_f1:+.4f}), only -> {only_f1:.4f}")

    # ---------------------------------------------------------- 5) Final check on TEST (once)
    test_all = mean_score(cols, data, args.seeds, "test")
    test_sel = mean_score(selected, data, args.seeds, "test")

    out = {"n_features_all": len(cols), "k_selected": k_sel,
           "selected": selected, "tolerance": args.tolerance, "seeds": args.seeds,
           "val_macro_f1_all": full_f1, "topk": topk, "ablation": ablation,
           "test_all": {"macro_f1": test_all[0], "acc": test_all[1]},
           "test_selected": {"macro_f1": test_sel[0], "acc": test_sel[1]}}
    (args.out_dir / "selected_features.json").write_text(
        json.dumps({"selected": selected, "k": k_sel}, indent=2), encoding="utf-8")
    (args.out_dir / "feature_selection.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")

    # ---------------------------------------------------------- readable summary
    L = [f"# Step 1: Feature selection (MI + SHAP + ablation)", "",
         f"- {len(cols)} candidate features, {len(le.classes_)} known devices, {args.seeds} seeds",
         f"- All decisions use the VAL split; TEST is reported once at the end.", "",
         "## Ranking (top 15 of combined MI-rank and SHAP-rank)", "",
         "| # | feature | group | MI | mean abs SHAP |", "|---|---|---|---|---|"]
    for i, (f, r) in enumerate(rank.head(15).iterrows(), 1):
        L.append(f"| {i} | {f} | {r.group} | {r.mi:.3f} | {r.shap:.3f} |")
    L += ["", "## Top-k curve (val macro-F1)", "", "| k | val macro-F1 |", "|---|---|"]
    L += [f"| {k} | {v['val_macro_f1']:.4f} |" for k, v in topk.items()]
    L += ["", f"Selected: top-{k_sel} features (smallest k within {args.tolerance} of the best).", "",
          "## Group ablation (val macro-F1; full set = %.4f)" % full_f1, "",
          "| group | #features | drop this group | change | only this group |", "|---|---|---|---|---|"]
    for g, a in ablation.items():
        L.append(f"| {g} | {a['n_features']} | {a['drop_group_val_f1']:.4f} | "
                 f"{a['drop_delta']:+.4f} | {a['only_group_val_f1']:.4f} |")
    L += ["", "## Final test result (once)", "",
          f"- All {len(cols)} features: macro-F1 {test_all[0]:.4f}, accuracy {test_all[1]:.4f}",
          f"- Selected {k_sel} features: macro-F1 {test_sel[0]:.4f}, accuracy {test_sel[1]:.4f}",
          "", f"Selected features: {', '.join(selected)}"]
    (args.out_dir / "feature_selection.md").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
