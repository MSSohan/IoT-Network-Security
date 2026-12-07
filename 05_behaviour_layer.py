"""
Steps 7-10 (L2 Behaviour):
  7)  Is the device behaving abnormally?  One autoencoder per DEVICE TYPE, trained on normal traffic only.
  8)  Which known attack is this?         LightGBM classifier on window features.
  9)  Raise an alert?                     Fusion rule: alert if autoencoder OR attack classifier fires.
  10) Why was this flagged?               SHAP (TreeExplainer) for the classifier; for alerts that only the
                                          autoencoder raised, the features with the largest reconstruction error.

IMPORTANT LIMITS OF THE DATA (see the report):
  * Attack labels are 0/1 only (inferred from file names). There is NO attack-type label, so step 8 is
    "attack vs normal", not "flood / brute force / replay / spoofing".
  * Attack windows exist for ONE device only (b8:27:eb:d7:50:f4, type 'uprint').
  * Device types are NOT in the data. TYPE_RULES below guesses them from the device name - please check it.

Needs : output/dataset_windows.csv, (optional) output/selected_features.json from 03
Output: output/behaviour_layer.json / .md, output/alert_explanations.csv

Usage:
    python 05_behaviour_layer.py
"""
import argparse
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import (load_dataset, load_selected_features, recon_error, to_matrix, train_ae)

warnings.filterwarnings("ignore")

# ---- device type guessed from the device name (first matching keyword wins). EDIT IF WRONG. ----
TYPE_RULES = [("uprint", "uprint"), ("sentry", "sentry"), ("plug", "smart_plug"),
              ("camera", "camera"), ("tv", "smart_tv"), ("alexa", "voice_assistant"),
              ("netatmo", "weather_station"), ("coffee", "coffee_maker"), ("bulb", "smart_bulb")]
MIN_TRAIN = 100        # a device type needs this many normal train windows to get its own autoencoder
MIN_ATTACK = 20        # a device needs this many attack windows to be used for attack evaluation
AE_EPOCHS = 100


def device_type(name):
    n = str(name).lower()
    return next((t for k, t in TYPE_RULES if k in n), "other")


def ae_err(model, d, cols):
    sc, ae, _ = model
    return recon_error(ae, sc.transform(to_matrix(d, cols)))


def new_lgbm(seed):
    return lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=15, min_child_samples=5,
                              class_weight="balanced", random_state=seed, n_jobs=1, verbose=-1)


def run_seed(df, cols, seed, keep=None):
    res = {}
    norm = df[df.use_for_id == 1]
    tr_n, va_n, te_n = (norm[norm.split == s] for s in ("train", "val", "test"))
    atk = df[df.is_attack_capture == 1]
    cnt = atk.groupby("device_mac").size()
    atk = atk[atk.device_mac.isin(cnt[cnt >= MIN_ATTACK].index)]
    atk_tr, atk_te = atk[atk.split == "train"], atk[atk.split == "test"]
    atk_types = set(atk.device_type)

    # ------------------------------------------------------------------ Step 7: AE per device type
    models, res["step7"] = {}, {}
    for t in sorted(norm.device_type.unique()):
        a, v, e = (d[d.device_type == t] for d in (tr_n, va_n, te_n))
        if len(a) < MIN_TRAIN or len(v) < 5 or len(e) < 5:
            continue
        sc = StandardScaler().fit(to_matrix(a, cols))
        ae = train_ae(sc.transform(to_matrix(a, cols)), epochs=AE_EPOCHS, seed=seed)
        m = (sc, ae, 0.0)
        thr = float(np.percentile(ae_err(m, v, cols), 95))      # 5 % false alarm on normal val
        models[t] = m = (sc, ae, thr)
        e_own = ae_err(m, e, cols)
        others = te_n[te_n.device_type != t]
        e_oth = ae_err(m, others, cols)
        r = {"n_train": int(len(a)), "false_alarm": float((e_own > thr).mean()),
             "impersonation_auroc": float(roc_auc_score(np.r_[np.zeros(len(e_own)), np.ones(len(e_oth))],
                                                        np.r_[e_own, e_oth])),
             "impersonation_detect": float((e_oth > thr).mean())}
        a_t = atk[atk.device_type == t]
        if len(a_t) >= MIN_ATTACK:
            e_at = ae_err(m, a_t, cols)
            e_at_te = ae_err(m, a_t[a_t.split == "test"], cols)
            r.update(attack_auroc=float(roc_auc_score(np.r_[np.zeros(len(e_own)), np.ones(len(e_at))],
                                                      np.r_[e_own, e_at])),
                     attack_detect_all=float((e_at > thr).mean()),
                     attack_detect_test=float((e_at_te > thr).mean()),
                     n_attack_all=int(len(a_t)), n_attack_test=int(len(e_at_te)))
        res["step7"][t] = r

    # ------------------------------------------------------------------ Step 8: LightGBM attack detector
    res["step8"], clfs = {}, {}
    in_type = te_n.device_type.isin(atk_types).to_numpy()
    for scope in ("all_normal", "attack_type_normal_only"):
        nor_tr = tr_n if scope == "all_normal" else tr_n[tr_n.device_type.isin(atk_types)]
        Xtr = np.vstack([to_matrix(nor_tr, cols), to_matrix(atk_tr, cols)])
        ytr = np.r_[np.zeros(len(nor_tr)), np.ones(len(atk_tr))]
        clf = new_lgbm(seed).fit(Xtr, ytr)
        clfs[scope] = clf
        p_n = clf.predict_proba(to_matrix(te_n, cols))[:, 1]
        p_a = clf.predict_proba(to_matrix(atk_te, cols))[:, 1]
        y_same = np.r_[np.zeros(in_type.sum()), np.ones(len(p_a))]
        pred_same = np.r_[p_n[in_type] > 0.5, p_a > 0.5]
        res["step8"][scope] = {
            "attack_detect": float((p_a > 0.5).mean()),
            "false_alarm_same_type": float((p_n[in_type] > 0.5).mean()),
            "false_alarm_other_types": float((p_n[~in_type] > 0.5).mean()),
            "auroc_same_type": float(roc_auc_score(y_same, np.r_[p_n[in_type], p_a])),
            "precision": float(precision_score(y_same, pred_same)),
            "recall": float(recall_score(y_same, pred_same)),
            "f1": float(f1_score(y_same, pred_same)),
            "n_train_normal": int(len(nor_tr)), "n_train_attack": int(len(atk_tr)),
            "n_test_attack": int(len(p_a))}

    # ------------------------------------------------------------------ Step 9: fusion (OR rule)
    clf = clfs["all_normal"]
    p_n = clf.predict_proba(to_matrix(te_n, cols))[:, 1]
    p_a = clf.predict_proba(to_matrix(atk_te, cols))[:, 1]

    def ae_flag(d):
        flag = np.zeros(len(d), bool)
        dt = d.device_type.to_numpy()
        for t, m in models.items():
            sel = dt == t
            if sel.any():
                flag[sel] = ae_err(m, d[sel], cols) > m[2]
        return flag

    ae_n, ae_a = ae_flag(te_n), ae_flag(atk_te)
    cl_n, cl_a = p_n > 0.5, p_a > 0.5
    same = in_type
    pt = {}
    for t in sorted(te_n.device_type.unique()):
        m = (te_n.device_type == t).to_numpy()
        pt[t] = {"ae": float(ae_n[m].mean()), "clf": float(cl_n[m].mean()),
                 "or": float((ae_n[m] | cl_n[m]).mean()), "has_ae": t in models}
    res["step9"] = {
        "attack_test": {"ae": float(ae_a.mean()), "clf": float(cl_a.mean()),
                        "or": float((ae_a | cl_a).mean()), "n": int(len(ae_a))},
        "normal_same_type_false_alarm": {"ae": float(ae_n[same].mean()), "clf": float(cl_n[same].mean()),
                                         "or": float((ae_n[same] | cl_n[same]).mean())},
        "normal_all_types_false_alarm": {"ae": float(ae_n.mean()), "clf": float(cl_n.mean()),
                                         "or": float((ae_n | cl_n).mean())},
        "false_alarm_by_type": pt}

    if keep is not None:
        keep.update(clf=clf, models=models, te_n=te_n, atk_te=atk_te, p_n=p_n, p_a=p_a,
                    ae_n=ae_n, ae_a=ae_a, cols=cols)
    return res


def explain(keep, out_dir, n_each=8):
    """Step 10: SHAP for classifier alerts, reconstruction error for autoencoder-only alerts."""
    cols, clf = keep["cols"], keep["clf"]
    te_n, atk_te = keep["te_n"], keep["atk_te"]
    allw = pd.concat([atk_te.assign(kind="attack"), te_n.assign(kind="normal")], ignore_index=True)
    p = np.r_[keep["p_a"], keep["p_n"]]
    ae_f = np.r_[keep["ae_a"], keep["ae_n"]]
    X = to_matrix(allw, cols)
    sv = shap.TreeExplainer(clf).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    glob = pd.Series(np.abs(sv).mean(0), index=cols).sort_values(ascending=False)

    flagged = (p > 0.5) | ae_f
    rng = np.random.default_rng(0)
    pick = lambda idx: (idx if len(idx) <= n_each else
                        np.sort(rng.choice(idx, n_each, replace=False)))
    idx_true = pick(np.where(flagged & (allw.kind == "attack").to_numpy())[0])
    idx_fa = pick(np.where(flagged & (allw.kind == "normal").to_numpy())[0])
    rows = []
    for kind, idxs in (("true_attack", idx_true), ("false_alarm", idx_fa)):
        for i in idxs:
            w = allw.iloc[i]
            if p[i] > 0.5:
                src, order = "classifier (SHAP)", np.argsort(-np.abs(sv[i]))[:3]
                why = [f"{cols[j]}={w[cols[j]]:.3g} ({sv[i, j]:+.2f})" for j in order]
            else:
                sc, ae, _ = keep["models"][w.device_type]
                x = sc.transform(to_matrix(allw.iloc[[i]], cols))
                err = ((recon_error_vec(ae, x)) ** 2)[0]
                order = np.argsort(-err)[:3]
                src = "autoencoder (reconstruction error)"
                why = [f"{cols[j]}={w[cols[j]]:.3g} (err {err[j]:.2f})" for j in order]
            rows.append({"kind": kind, "device": w.device_name, "type": w.device_type,
                         "win_start": w.win_start, "alert_source": src, "clf_prob": round(float(p[i]), 3),
                         "ae_flag": bool(ae_f[i]), "top_features": " | ".join(why)})
    ex = pd.DataFrame(rows)
    ex.to_csv(out_dir / "alert_explanations.csv", index=False)
    return glob, ex


def recon_error_vec(ae, x):
    import torch
    with torch.no_grad():
        xt = torch.tensor(x, dtype=torch.float32)
        return (ae(xt) - xt).numpy()


def flat(d, p=""):
    o = {}
    for k, v in d.items():
        if isinstance(v, dict):
            o.update(flat(v, f"{p}{k}|"))
        elif isinstance(v, (bool, np.bool_)):
            continue
        elif isinstance(v, (int, float)):
            o[f"{p}{k}"] = v
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("output"))
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    df = load_dataset(args.dataset)
    df["device_type"] = df.device_name.map(device_type)
    cols = load_selected_features(df)
    print(f"{len(cols)} features; device types: {sorted(df.device_type.unique())}")

    keep, runs = {}, []
    for s in range(args.seeds):
        print(f"--- seed {s} ---")
        runs.append(run_seed(df, cols, s, keep if s == 0 else None))

    F = pd.DataFrame([flat(r) for r in runs])
    S = {c: {"mean": float(F[c].mean()), "std": float(F[c].std(ddof=0))} for c in F.columns}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    glob, ex = explain(keep, args.out_dir)
    (args.out_dir / "behaviour_layer.json").write_text(json.dumps(
        {"features": cols, "type_rules": TYPE_RULES, "summary": S, "runs": runs,
         "shap_global_importance": glob.round(4).to_dict()}, indent=2, default=float), encoding="utf-8")

    g = lambda k: f"{S[k]['mean']:.3f} ± {S[k]['std']:.3f}" if k in S else "-"
    L = ["# Steps 7-10: Behaviour layer", "",
         f"- {len(cols)} features, {args.seeds} seeds (mean ± std). Thresholds: autoencoder = 95th percentile of normal val error; classifier = probability 0.5.",
         "- Device types are guessed from names (TYPE_RULES in the script).",
         "- Attack windows exist for one device only; attack labels are 0/1 inferred from file names (no attack type).", "",
         "## Step 7: autoencoder per device type", "",
         "'False alarm' = normal test windows flagged. 'Impersonation' = normal test windows of OTHER device types "
         "fed to this type's autoencoder (should be flagged).", "",
         "| device type | train windows | false alarm | impersonation AUROC | impersonation detected |",
         "|---|---|---|---|---|"]
    for t in runs[0]["step7"]:
        b = f"step7|{t}|"
        L.append(f"| {t} | {runs[0]['step7'][t]['n_train']} | {g(b + 'false_alarm')} | "
                 f"{g(b + 'impersonation_auroc')} | {g(b + 'impersonation_detect')} |")
    for t, r in runs[0]["step7"].items():
        if "attack_auroc" in r:
            b = f"step7|{t}|"
            L += ["", f"Attack windows on type **{t}** ({r['n_attack_all']} windows, {r['n_attack_test']} in test; "
                      f"the autoencoder never saw attacks):", "",
                  f"- AUROC (normal test vs attack): {g(b + 'attack_auroc')}",
                  f"- Attack windows detected, all: {g(b + 'attack_detect_all')}, test only: {g(b + 'attack_detect_test')}"]
    L += ["", "## Step 8: LightGBM attack vs normal", "",
          "| training normal data | attack detected | false alarm (same type) | false alarm (other types) | AUROC (same type) | precision | recall | F1 |",
          "|---|---|---|---|---|---|---|---|"]
    for sc_ in ("all_normal", "attack_type_normal_only"):
        b = f"step8|{sc_}|"
        L.append(f"| {sc_} | {g(b + 'attack_detect')} | {g(b + 'false_alarm_same_type')} | "
                 f"{g(b + 'false_alarm_other_types')} | {g(b + 'auroc_same_type')} | {g(b + 'precision')} | "
                 f"{g(b + 'recall')} | {g(b + 'f1')} |")
    L += ["", "('same type' = windows from device types that have attack data, i.e. uprint.)", "",
          "## Step 9: fusion (alert = autoencoder OR classifier), test windows", "",
          "| set | autoencoder | classifier | OR fusion |", "|---|---|---|---|"]
    for lab, k in (("attack windows: detected", "attack_test"),
                   ("normal, same type: false alarm", "normal_same_type_false_alarm"),
                   ("normal, all types: false alarm", "normal_all_types_false_alarm")):
        L.append(f"| {lab} | {g(f'step9|{k}|ae')} | {g(f'step9|{k}|clf')} | {g(f'step9|{k}|or')} |")
    L += ["", "False alarm by device type (OR fusion):", ""]
    for t, r in runs[0]["step9"]["false_alarm_by_type"].items():
        note = "" if r["has_ae"] else " (no autoencoder: too little data)"
        L.append(f"- {t}: {g(f'step9|false_alarm_by_type|{t}|or')}{note}")
    L += ["", "## Step 10: why was it flagged?", "",
          "Global SHAP importance of the attack classifier (mean |SHAP|, seed 0):", ""]
    L += [f"- {f}: {v:.3f}" for f, v in glob.head(8).items()]
    L += ["", "Example alerts are in `alert_explanations.csv` (SHAP for classifier alerts, "
              "reconstruction error for autoencoder-only alerts)."]
    (args.out_dir / "behaviour_layer.md").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
