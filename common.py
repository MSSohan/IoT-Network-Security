"""
Shared helpers for the pipeline scripts (03 ... 06).

Re-uses the encoder / Mahalanobis / autoencoder code that already exists in
02_train_models.py, so nothing is duplicated.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

_spec = importlib.util.spec_from_file_location("train02", HERE / "02_train_models.py")
train02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train02)

# re-exported from 02_train_models.py
feature_cols = train02.feature_cols
to_matrix = train02.to_matrix
set_seed = train02.set_seed
train_encoder = train02.train_encoder
embed = train02.embed
Mahalanobis = train02.Mahalanobis
train_ae = train02.train_ae
recon_error = train02.recon_error

# ------------------------------------------------------------------ feature groups
FEATURE_GROUPS = {
    "volume":      ["n_packets", "rate_pps", "bytes_sum"],
    "pkt_size":    ["bytes_mean", "bytes_std", "bytes_min", "bytes_max",
                    "frac_small_pkt", "frac_large_pkt"],
    "timing":      ["iat_mean", "iat_std", "iat_min", "iat_max"],
    "protocol":    ["frac_tcp", "frac_udp", "frac_non_ip", "frac_broadcast"],
    "destination": ["uniq_dst_ip", "uniq_dst_port", "uniq_dst_mac"],
    "ip_tcp_hdr":  ["ttl_mean", "ttl_std", "win_mean", "win_std"],
    "ports":       ["frac_high_dport", "frac_port_http", "frac_port_https",
                    "frac_port_dns", "frac_port_mqtt", "frac_port_mqtts",
                    "frac_port_ntp"],
}


def load_dataset(path=None):
    path = Path(path) if path else HERE / "output" / "dataset_windows.csv"
    return pd.read_csv(path)


def load_selected_features(df):
    """Use output/selected_features.json (from 03) if present, else all features."""
    p = HERE / "output" / "selected_features.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["selected"]
    return feature_cols(df)
