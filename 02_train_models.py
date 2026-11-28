"""
Steps C01-C03: Train and test models using the dataset.

  C01  LightGBM (+ RandomForest for comparison) : Identify known devices
  C02  Contrastive Encoder (SupCon)          : Device fingerprint (embedding)
       + kNN Identify devices using kNN
       + Mahalanobis distance                  : Detect unknown devices (tested using holdout devices)
  C03  Autoencoder                           : Learn normal traffic and detect attack captures

Output (in the output/ folder):
  results.json, results.md, embeddings_dataset.csv, embedding_tsne.png

How to run:
    python 02_train_models.py --dataset output/dataset_windows.csv
    (To preserve previous results: --out-dir output_v2)

Note: If sklearn.manifold (TSNE) is blocked by Windows Application Control,
the script will not stop; it will generate the plot using NumPy-based PCA instead.
"""
import argparse
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

META = {"win_start", "device_mac", "device_name", "source_file", "is_attack_capture",
        "capture_date", "split", "is_holdout_device", "use_for_id"}


# ---------------------------------------------------------------- Helper functions
def feature_cols(df):
    return [c for c in df.columns if c not in META]


def to_matrix(df, cols):
    """Use log1p to handle heavy-tailed features; all features are non-negative."""
    return np.log1p(df[cols].clip(lower=0).to_numpy(dtype=np.float64))


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def pca_2d(E):
    """2D PCA (SVD) using only NumPy, without sklearn."""
    Ec = E - E.mean(0)
    _, _, vt = np.linalg.svd(Ec, full_matrices=False)
    return Ec @ vt[:2].T


def project_2d(E):
    """Try t-SNE; fall back to PCA if a DLL is blocked. Returns (xy, method name)."""
    try:
        from sklearn.manifold import TSNE
        xy = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(E)
        return xy, "t-SNE"
    except Exception as e:  # ImportError (DLL load failed) সহ সব
        print(f"t-SNE চালানো গেল না ({type(e).__name__}); PCA ব্যবহার হচ্ছে।")
        return pca_2d(E), "PCA"


# ---------------------------------------------------------------- Contrastive Encoder
class Encoder(nn.Module):
    def __init__(self, d_in, d_emb=64, d_hid=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid), nn.BatchNorm1d(d_hid), nn.ReLU(),
            nn.Linear(d_hid, d_hid), nn.BatchNorm1d(d_hid), nn.ReLU(),
            nn.Linear(d_hid, d_emb))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def supcon_loss(z, y, tau=0.1):
    """Supervised Contrastive loss: pull embeddings from the same device closer and push embeddings from different devices farther apart."""
    n = z.size(0)
    n = z.size(0)
    sim = z @ z.T / tau
    self_mask = torch.eye(n, dtype=torch.bool)
    sim = sim.masked_fill(self_mask, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~self_mask
    cnt = pos.sum(1)
    loss = -(log_prob * pos).sum(1) / cnt.clamp(min=1)
    return loss[cnt > 0].mean()


def train_encoder(Xtr, ytr, n_classes, epochs=40, steps=40, k_per_class=16, seed=0):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    enc = Encoder(Xtr.shape[1])
    opt = torch.optim.Adam(enc.parameters(), lr=2e-3, weight_decay=1e-5)
    idx_by_class = [np.where(ytr == c)[0] for c in range(n_classes)]
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    for _ in range(epochs):
        enc.train()
        for _ in range(steps):
            batch = np.concatenate([rng.choice(ix, k_per_class, replace=len(ix) < k_per_class)
                                    for ix in idx_by_class])
            xb = Xt[batch] + 0.05 * torch.randn(len(batch), Xt.shape[1])
            loss = supcon_loss(enc(xb), yt[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    enc.eval()
    return enc


@torch.no_grad()
def embed(enc, X):
    return enc(torch.tensor(X, dtype=torch.float32)).numpy()


# ---------------------------------------------------------------- Mahalanobis
class Mahalanobis:
    """Class means + one shared (tied) covariance matrix."""

    def fit(self, E, y, n_classes):
        self.means = np.stack([E[y == c].mean(0) for c in range(n_classes)])
        centered = E - self.means[y]
        cov = centered.T @ centered / len(E)
        cov += 1e-2 * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])  # ridge
        self.prec = np.linalg.pinv(cov)
        return self

    def score(self, E):
        d = E[:, None, :] - self.means[None, :, :]
        m = np.einsum("nkd,de,nke->nk", d, self.prec, d)
        return m.min(1)


# ---------------------------------------------------------------- Autoencoder
class AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 8))
        self.dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def train_ae(X, epochs=150, seed=0):
    set_seed(seed)
    ae = AE(X.shape[1])
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    Xt = torch.tensor(X, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            b = Xt[perm[i:i + 64]]
            loss = F.mse_loss(ae(b), b)
            opt.zero_grad()
            loss.backward()
            opt.step()
    ae.eval()
    return ae


@torch.no_grad()
def recon_error(ae, X):
    Xt = torch.tensor(X, dtype=torch.float32)
    return ((ae(Xt) - Xt) ** 2).mean(1).numpy()


# ---------------------------------------------------------------- এক seed-এর পুরো রান
def run_seed(df, cols, seed, art):
    res = {}
    ident = df[df.use_for_id == 1]
    known = ident[ident.is_holdout_device == 0]
    unknown = ident[ident.is_holdout_device == 1]

    le = LabelEncoder().fit(known.device_mac)
    n_cls = len(le.classes_)
    tr, va, te = (known[known.split == s] for s in ("train", "val", "test"))
    ytr, yva, yte = (le.transform(d.device_mac) for d in (tr, va, te))

    scaler = StandardScaler().fit(to_matrix(tr, cols))
    Xtr, Xva, Xte = (scaler.transform(to_matrix(d, cols)) for d in (tr, va, te))
    Xun = scaler.transform(to_matrix(unknown, cols))

    # ---- C01: LightGBM + RandomForest
    clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                             min_child_samples=5, class_weight="balanced",
                             random_state=seed, n_jobs=2, verbose=-1)
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)],
            callbacks=[lgb.early_stopping(30, verbose=False)])
    p_lgb = clf.predict_proba(Xte)
    res["lgbm_acc"] = accuracy_score(yte, p_lgb.argmax(1))
    res["lgbm_macro_f1"] = f1_score(yte, p_lgb.argmax(1), average="macro")
    rf = RandomForestClassifier(300, class_weight="balanced", random_state=seed, n_jobs=2)
    rf.fit(Xtr, ytr)
    res["rf_acc"] = accuracy_score(yte, rf.predict(Xte))
    res["rf_macro_f1"] = f1_score(yte, rf.predict(Xte), average="macro")

    # ---- C02: Contrastive Encoder
    enc = train_encoder(Xtr, ytr, n_cls, seed=seed)
    Etr, Eva, Ete, Eun = (embed(enc, X) for X in (Xtr, Xva, Xte, Xun))
    knn = KNeighborsClassifier(5, metric="cosine", weights="distance").fit(Etr, ytr)
    res["enc_knn_acc"] = accuracy_score(yte, knn.predict(Ete))
    res["enc_knn_macro_f1"] = f1_score(yte, knn.predict(Ete), average="macro")

    # ---- C02: Mahalanobis unknown-device detection
    mh = Mahalanobis().fit(Etr, ytr, n_cls)
    s_va, s_te, s_un = mh.score(Eva), mh.score(Ete), mh.score(Eun)
    thr = np.percentile(s_va, 95)  # set the threshold using validation data: accept 95% of known samples
    y_unk = np.r_[np.zeros(len(s_te)), np.ones(len(s_un))]
    res["maha_auroc"] = roc_auc_score(y_unk, np.r_[s_te, s_un])
    res["maha_known_accept"] = float((s_te <= thr).mean())
    res["maha_unknown_detect"] = float((s_un > thr).mean())
    # comparison: identify unknown devices using the 'maximum probability' from the general model
    conf = np.r_[1 - p_lgb.max(1), 1 - clf.predict_proba(Xun).max(1)]
    res["lgbm_maxprob_auroc"] = roc_auc_score(y_unk, conf)
    per_dev = {}
    for mac in unknown.device_mac.unique():
        m = (unknown.device_mac == mac).to_numpy()
        per_dev[mac] = float((s_un[m] > thr).mean())
    res["maha_unknown_detect_per_device"] = per_dev

    # ---- C03: Autoencoder (learn normal traffic and detect attack captures)
    atk_macs = df[df.is_attack_capture == 1].device_mac.unique()
    both = [m for m in atk_macs
            if ((df.device_mac == m) & (df.use_for_id == 1)).any()]
    ae_res = {}
    for mac in both:
        nor = df[(df.device_mac == mac) & (df.use_for_id == 1)]
        atk = df[(df.device_mac == mac) & (df.is_attack_capture == 1)]
        ntr, nva, nte = (nor[nor.split == s] for s in ("train", "val", "test"))
        sc2 = StandardScaler().fit(to_matrix(ntr, cols))
        Atr, Ava, Ate, Aat = (sc2.transform(to_matrix(d, cols)) for d in (ntr, nva, nte, atk))
        ae = train_ae(Atr, seed=seed)
        e_va, e_te, e_at = recon_error(ae, Ava), recon_error(ae, Ate), recon_error(ae, Aat)
        t = np.percentile(e_va, 95)
        ae_res[mac] = {
            "normal_test": len(e_te), "attack": len(e_at),
            "auroc": roc_auc_score(np.r_[np.zeros(len(e_te)), np.ones(len(e_at))],
                                   np.r_[e_te, e_at]),
            "attack_detect": float((e_at > t).mean()),
            "false_alarm": float((e_te > t).mean())}
    res["autoencoder"] = ae_res

    if seed == 0:  # For saving artifacts
        art.update(le=le, scaler=scaler, enc=enc, cols=cols)
    return res


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("output/dataset_windows.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("output"))
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    df = pd.read_csv(args.dataset)
    cols = feature_cols(df)
    print(f"Dataset: {len(df)} windows, {len(cols)} features")

    runs, art = [], {}
    for s in range(args.seeds):
        print(f"--- seed {s} ---")
        r = run_seed(df, cols, s, art)
        runs.append(r)
        print({k: round(v, 4) for k, v in r.items() if isinstance(v, float)})

    flat = pd.DataFrame([flatten(r) for r in runs])
    summary = {c: {"mean": float(flat[c].mean()), "std": float(flat[c].std(ddof=0))}
               for c in flat.columns}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.json").write_text(
        json.dumps({"summary": summary, "runs": runs}, indent=2, default=float),
        encoding="utf-8")

    # ---- Embedding dataset (all windows using the seed 0 encoder)
    X_all = art["scaler"].transform(to_matrix(df, cols))
    E_all = embed(art["enc"], X_all)
    emb = pd.DataFrame(E_all, columns=[f"e{i}" for i in range(E_all.shape[1])])
    keep = ["device_mac", "device_name", "split", "is_holdout_device",
            "is_attack_capture", "use_for_id", "win_start"]
    pd.concat([df[keep].reset_index(drop=True), emb], axis=1).to_csv(
        args.out_dir / "embeddings_dataset.csv", index=False)

    # ---- 2D plot (t-SNE; use PCA if blocked)
    ident = df.use_for_id == 1
    sel = np.where(ident)[0]
    rng = np.random.default_rng(0)
    if len(sel) > 3000:
        sel = rng.choice(sel, 3000, replace=False)
    xy, method = project_2d(E_all[sel])
    fig, ax = plt.subplots(figsize=(9, 7))
    macs = df.device_mac.to_numpy()[sel]
    names = dict(zip(df.device_mac, df.device_name))
    hold = df.is_holdout_device.to_numpy()[sel] == 1
    cmap = plt.get_cmap("tab20")
    for i, m in enumerate(sorted(set(macs))):
        mk = macs == m
        ax.scatter(xy[mk, 0], xy[mk, 1], s=8, color=cmap(i % 20),
                   marker="x" if hold[mk].any() else "o",
                   label=f"{names[m][:22]}{' (unseen)' if hold[mk].any() else ''}")
    ax.legend(fontsize=7, markerscale=2, loc="best")
    ax.set_title(f"Contrastive Encoder fingerprint ({method}): x = unseen device")
    fig.tight_layout()
    fig.savefig(args.out_dir / "embedding_tsne.png", dpi=130)

     # ---- Summary of results
    g = lambda k: f"{summary[k]['mean']:.3f} ± {summary[k]['std']:.3f}"
    lines = [
        f"# Results ({args.seeds}seeds: mean ± standard deviation)", "",
        "## C01/C02 Known-device identification (test)",
        f"- LightGBM   : accuracy {g('lgbm_acc')}, macro-F1 {g('lgbm_macro_f1')}",
        f"- RandomForest: accuracy {g('rf_acc')}, macro-F1 {g('rf_macro_f1')}",
        f"- Contrastive Encoder + kNN: accuracy {g('enc_knn_acc')}, macro-F1 {g('enc_knn_macro_f1')}",
        "", "## C02 unseen devices detection (holdout devices)",
        f"- Mahalanobis AUROC       : {g('maha_auroc')}",
        f"- LightGBM (max-prob) AUROC: {g('lgbm_maxprob_auroc')}",
        f"- Known-device acceptance rate         : {g('maha_known_accept')}",
        f"- unseen detect detection rate       : {g('maha_unknown_detect')}",
        "", "## C03 Autoencoder (Normal vs. attack captures)"]
    for k in [k for k in summary if k.startswith("autoencoder.") and k.endswith(".auroc")]:
        mac = k.split(".")[1]
        lines.append(f"- {mac}: AUROC {g(k)}, attack detection {g(f'autoencoder.{mac}.attack_detect')}, "
                     f"false alarm {g(f'autoencoder.{mac}.false_alarm')}")
    (args.out_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()