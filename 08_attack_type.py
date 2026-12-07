"""
Attack TYPE classification. Needs attack_labels.csv written by you:
    source_file,start_sec,end_sec,attack_type
(seconds counted from the first window of that file). If the file is missing, a template is created.

Usage:  python 08_attack_type.py
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from common import load_dataset, load_selected_features, to_matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=None)
    ap.add_argument("--labels", type=Path, default=Path("attack_labels.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("output"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(args.dataset)
    cols = load_selected_features(df)

    if not args.labels.exists():
        files = df[df.is_attack_capture == 1].source_file.unique()
        pd.DataFrame({"source_file": files, "start_sec": "", "end_sec": "",
                      "attack_type": ""}).to_csv(args.labels, index=False)
        raise SystemExit(f"Template created: {args.labels}. Fill it in and run again.")

    lab = pd.read_csv(args.labels).dropna()
    if lab.empty:
        raise SystemExit("The labels file has no complete rows.")
    rel = df.win_start - df.groupby("source_file").win_start.transform("min")
    df["attack_type"] = None
    for r in lab.itertuples():
        m = (df.source_file == r.source_file) & rel.between(r.start_sec, r.end_sec)
        df.loc[m, "attack_type"] = r.attack_type

    normal = df[df.use_for_id == 1].assign(attack_type="normal")
    train = [normal[normal.split == "train"]]
    test = [normal[normal.split == "test"]]
    # each (file, type): first 70% train, last 30% test, one window gap
    for key, g in df.dropna(subset=["attack_type"]).groupby(["source_file", "attack_type"]):
        g = g.sort_values("win_start")
        if len(g) < 20:
            print(f"Skipped {key}: only {len(g)} windows")
            continue
        cut = int(len(g) * 0.7)
        train.append(g.iloc[:cut])
        test.append(g.iloc[cut + 1:])
    train, test = pd.concat(train), pd.concat(test)
    if train.attack_type.nunique() < 2:
        raise SystemExit("No attack type has enough windows.")

    clf = lgb.LGBMClassifier(n_estimators=150, num_leaves=15, class_weight="balanced",
                             random_state=0, verbose=-1)
    clf.fit(to_matrix(train, cols), train.attack_type)
    pred = clf.predict(to_matrix(test, cols))
    report = classification_report(test.attack_type, pred, zero_division=0)
    print(report)
    (args.out_dir / "attack_type_report.txt").write_text(report, encoding="utf-8")
    ConfusionMatrixDisplay.from_predictions(test.attack_type, pred, xticks_rotation=45)
    plt.tight_layout()
    plt.savefig(args.out_dir / "attack_type_confusion.png", dpi=150)


if __name__ == "__main__":
    main()
