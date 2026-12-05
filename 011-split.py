"""
Split output/dataset_windows.csv into one CSV per device (grouped by MAC).

Output: output/per_device/<device_name>__<mac>.csv

Usage:
    python 02_split_by_device.py
    python 02_split_by_device.py --input output/dataset_windows.csv --out-dir output/per_device
"""
import argparse
import re
from pathlib import Path

import pandas as pd


def safe(text: str) -> str:
    """Keep only letters, digits, space, dot, underscore and hyphen."""
    return re.sub(r"[^\w .\-]", "", str(text)).strip().replace(" ", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("output/dataset_windows.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("output/per_device"))
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for mac, g in df.groupby("device_mac"):
        name = safe(g["device_name"].iloc[0])
        mac_part = safe(str(mac).replace(":", "-"))
        path = args.out_dir / f"{name}__{mac_part}.csv"
        g.to_csv(path, index=False)
        print(f"{path.name:70s} {len(g):6d} windows")

    print(f"\nTotal devices: {df['device_mac'].nunique()} -> {args.out_dir}")


if __name__ == "__main__":
    main()