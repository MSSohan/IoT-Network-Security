
"""
Step C00: Create a window-based dataset from packet-level CSV files.

Input : ThesisData/csv_files/*.csv (Packets from each device, including Source MAC)
Output: output/dataset_windows.csv (Each row represents one window)
        output/dataset_summary.txt

Compatible with Windows / Linux / macOS (using pathlib).

Usage:
    python 01_make_dataset.py --data-dir "C:\\path\\to\\ThesisData\\csv_files"
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --- Excluded features: IP, MAC, Checksum (These can reveal device identity and cause data leakage) ---
PORTS = {"http": 80, "https": 443, "dns": 53, "mqtt": 1883, "mqtts": 8883, "ntp": 123}

# Based on available filenames: Identifies captures where attacks were performed
ATTACK_HINTS = ("attacksplug", "attck")


def device_name_from_file(path: Path) -> str:
    """Extract the device name by removing the MAC address suffix (_xx_xx_xx_xx_xx_xx) from the filename."""
    parts = path.stem.split("_")
    if len(parts) > 6 and all(len(p) == 2 for p in parts[-6:]):
        parts = parts[:-6]
    return "_".join(parts).strip()


def window_features(g: pd.DataFrame, win: float) -> dict:
    """Extract features from the packets within a single window."""
    n = len(g)
    size = g["Packet Length"].to_numpy(dtype=float)
    ts = np.sort(g["Timestamp"].to_numpy(dtype=float))
    iat = np.diff(ts) if n > 1 else np.array([0.0])
    proto = g["Protocol"].to_numpy()
    dport = g["Destination Port"].to_numpy()
    sport = g["Source Port"].to_numpy()
    ip_mask = proto > 0
    n_ip = max(int(ip_mask.sum()), 1)

    f = {
        "n_packets": n,
        "rate_pps": n / win,
        "bytes_sum": size.sum(),
        "bytes_mean": size.mean(),
        "bytes_std": size.std(),
        "bytes_min": size.min(),
        "bytes_max": size.max(),
        "iat_mean": iat.mean(),
        "iat_std": iat.std(),
        "iat_min": iat.min(),
        "iat_max": iat.max(),
        "frac_tcp": (proto == 6).mean(),
        "frac_udp": (proto == 17).mean(),
        "frac_non_ip": (proto == 0).mean(),  # ARP, LLC, etc.
        "frac_broadcast": (g["Destination MAC"] == "ff:ff:ff:ff:ff:ff").mean(),
        "uniq_dst_ip": g.loc[ip_mask, "Destination IP"].nunique(),
        "uniq_dst_port": len(set(dport[ip_mask])),
        "uniq_dst_mac": g["Destination MAC"].nunique(),
        "ttl_mean": g.loc[ip_mask, "TTL"].mean() if ip_mask.any() else 0.0,
        "ttl_std": g.loc[ip_mask, "TTL"].std(ddof=0) if ip_mask.any() else 0.0,
        "win_mean": g.loc[ip_mask, "Window Size"].mean() if ip_mask.any() else 0.0,
        "win_std": g.loc[ip_mask, "Window Size"].std(ddof=0) if ip_mask.any() else 0.0,
        "frac_small_pkt": (size <= 100).mean(),
        "frac_large_pkt": (size >= 1000).mean(),
        "frac_high_dport": ((dport >= 1024) & ip_mask).sum() / n_ip,
    }

    for name, p in PORTS.items():
        f[f"frac_port_{name}"] = (((dport == p) | (sport == p)) & ip_mask).sum() / n_ip

    return f


def build_windows(csv_path: Path, win: float, min_pkts: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["Timestamp", "Source MAC"])

    for c in ["Packet Length", "Protocol", "Source Port", "Destination Port",
              "TTL", "Window Size"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    df = df.sort_values("Timestamp")
    mac = df["Source MAC"].mode().iloc[0]
    t0 = df["Timestamp"].min()
    df["win_id"] = ((df["Timestamp"] - t0) // win).astype(int)

    rows = []
    for wid, g in df.groupby("win_id"):
        if len(g) < min_pkts:
            continue

        f = window_features(g, win)
        f["win_start"] = t0 + wid * win
        rows.append(f)

    out = pd.DataFrame(rows)

    if out.empty:
        return out

    out["device_mac"] = mac
    out["device_name"] = device_name_from_file(csv_path)
    out["source_file"] = csv_path.name
    out["is_attack_capture"] = int(any(h in csv_path.name.lower() for h in ATTACK_HINTS))
    out["capture_date"] = pd.to_datetime(out["win_start"], unit="s").dt.strftime("%Y-%m-%d")

    # Chronological split: First 60% of each file = train, next 20% = validation, last 20% = test.
    # One window is removed at each split boundary to prevent leakage between adjacent windows.
    n = len(out)
    pos = np.arange(n) / n
    split = np.where(pos < 0.6, "train", np.where(pos < 0.8, "val", "test"))
    out["split"] = split

    boundary = np.where(split[1:] != split[:-1])[0] + 1
    out = out.drop(index=out.index[np.clip(boundary, 0, n - 1)]).reset_index(drop=True)

    return out


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("output"))
    ap.add_argument("--window", type=float, default=5.0, help="Window duration in seconds")
    ap.add_argument("--min-packets", type=int, default=3)

    ap.add_argument("--holdout", nargs="*", default=None,
                    help="MAC addresses of devices reserved for unknown-device testing (empty = automatic selection)")

    ap.add_argument("--n-holdout", type=int, default=3)

    ap.add_argument("--min-windows", type=int, default=50,
                    help="Devices with fewer than this number of normal traffic windows will be excluded from device identification")

    args = ap.parse_args()

    files = sorted(args.data_dir.glob("*.csv"))

    if not files:
        raise SystemExit(f"No CSV files found: {args.data_dir}")

    parts = []

    for f in files:
        w = build_windows(f, args.window, args.min_packets)
        print(f"{f.name[:55]:55s} -> {len(w):5d} windows")

        if len(w):
            parts.append(w)

    data = pd.concat(parts, ignore_index=True)

    # Holdout device selection:
    # If selected automatically, choose 3 devices with a moderate number of windows (>=150 and <=2000).
    # Attack captures are excluded.
    # Selecting devices with very little data could make the evaluation unreliable.
    counts = data[data.is_attack_capture == 0].groupby("device_mac").size()

    if args.holdout:
        holdout = args.holdout
    else:
        cand = counts[(counts >= 150) & (counts <= 2000)].sort_values()
        idx = np.linspace(0, len(cand) - 1, args.n_holdout).round().astype(int)
        holdout = list(cand.index[sorted(set(idx))])

    data["is_holdout_device"] = data["device_mac"].isin(holdout).astype(int)

    # Assign one device name to each MAC address using the filename with the highest number of windows.
    best = (data[data.is_attack_capture == 0].groupby(["device_mac", "device_name"])
            .size().reset_index(name="n").sort_values("n", ascending=False)
            .drop_duplicates("device_mac").set_index("device_mac")["device_name"])

    data["device_name"] = data["device_mac"].map(best).fillna(data["device_name"])

    # use_for_id: Indicates whether a device's data is suitable for device identification.
    # Attack captures are excluded.
    # Devices with fewer than --min-windows normal traffic windows are excluded.
    normal_counts = data[data.is_attack_capture == 0].groupby("device_mac").size()
    ok_macs = set(normal_counts[normal_counts >= args.min_windows].index)

    data["use_for_id"] = ((data.is_attack_capture == 0)
                          & data.device_mac.isin(ok_macs)).astype(int)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = args.out_dir / "dataset_windows.csv"
    data.to_csv(out_csv, index=False)

    # Generate dataset summary.
    lines = [
        f"Window = {args.window}s, Minimum packets = {args.min_packets}",
        f"Total windows: {len(data)}, Total devices (MAC): {data.device_mac.nunique()}",
        f"Holdout devices (unknown-device testing): {holdout}",
        "",
        "Windows per device (train/val/test):"
    ]

    tab = data.pivot_table(
        index=["device_mac", "device_name"],
        columns="split",
        values="n_packets",
        aggfunc="count",
        fill_value=0
    )

    lines.append(tab.to_string())

    text = "\n".join(lines)

    (args.out_dir / "dataset_summary.txt").write_text(text, encoding="utf-8")

    print("\n" + text)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
