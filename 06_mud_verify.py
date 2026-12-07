"""
Step 6 (L1 Identity): Is the manufacturer signature genuine?   MUD (RFC 8520) profile + signature check.

What this script does
  1. Builds a small PKI (vendor root CA + vendor signer, and an unrelated ATTACKER CA) with `cryptography`.
  2. For every device, builds an RFC 8520-shaped MUD file (from-device ACL: protocol + destination port)
     from the first 60 % of the device's NORMAL packets ("vendor lab capture"), and signs it as a detached
     CMS / PKCS#7 signature with `openssl cms` (RFC 8520 requires a detached CMS signature over the MUD file).
  3. verify_package() = the real check a gateway would run:
        a) verify the detached signature against the vendor root CA   -> otherwise REJECT
        b) parse the MUD file that passed (a) and compare the device's live "probation" traffic with it
           match >= accept  -> ACCEPT,   match < reject -> REJECT,   in between -> ASK_ADMIN
  4. Tests it: genuine package, tampered file, attacker-signed file, then behaviour tests on real traffic
     (genuine device, other device types, other units of the same type, the attack capture).

IMPORTANT
  * The dataset has NO real vendor MUD files. The "vendor profiles" here are synthetic, built from your own
    captures. The signature code is real (openssl CMS); the profiles are only a stand-in.
  * The MUD file is RFC 8520-SHAPED (mud container + ietf-access-control-list ACEs). It is not validated
    against the full YANG model.
  * The captures only contain packets sent BY the device, so only a from-device policy is built.

Needs : output/dataset_windows.csv (device names), output/ThesisData/csv_files/*.csv, openssl, cryptography
Output: output/mud_verify.json / .md, output/mud_demo/ (public files only: CA cert, MUD files, signatures)

Usage:
    python 06_mud_verify.py
    python 06_mud_verify.py --accept 0.95 --reject 0.80 --segment-seconds 120
"""
import argparse
import datetime as dt
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("behav05", HERE / "05_behaviour_layer.py")
behav05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(behav05)
device_type = behav05.device_type

ATTACK_HINTS = ("attacksplug", "attck")      # same rule as 01_make_dataset.py
EPHEMERAL_FROM = 10000                        # destination ports >= this are collapsed into one 'high port' rule
MIN_IP_PACKETS = 20                           # a probation segment needs at least this many IP packets


# ======================================================================= PKI + CMS (real crypto)
def _name(cn):
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])


def make_ca(cn):
    key = ec.generate_private_key(ec.SECP256R1())
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(_name(cn)).issuer_name(_name(cn))
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=False, content_commitment=False, key_encipherment=False,
                                         data_encipherment=False, key_agreement=False, key_cert_sign=True,
                                         crl_sign=True, encipher_only=False, decipher_only=False), critical=True)
            .sign(key, hashes.SHA256()))
    return key, cert


def make_signer(cn, ca_key, ca_cert):
    key = ec.generate_private_key(ec.SECP256R1())
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(_name(cn)).issuer_name(ca_cert.subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=365))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False,
                                         data_encipherment=False, key_agreement=False, key_cert_sign=False,
                                         crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
            .sign(ca_key, hashes.SHA256()))
    return key, cert


def write_pem(path, obj, private=False):
    if private:
        data = obj.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                 serialization.NoEncryption())
    else:
        data = obj.public_bytes(serialization.Encoding.PEM)
    Path(path).write_bytes(data)


def cms_sign(mud_path, sig_path, signer_pem, signer_key_pem):
    """Detached CMS signature (DER) over the MUD file, as RFC 8520 requires."""
    r = subprocess.run(["openssl", "cms", "-sign", "-binary", "-in", str(mud_path), "-signer", str(signer_pem),
                        "-inkey", str(signer_key_pem), "-outform", "DER", "-out", str(sig_path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"openssl cms -sign failed: {r.stderr.strip()}")


def cms_verify(mud_path, sig_path, ca_pem):
    """True only if the detached signature is valid AND chains to ca_pem."""
    r = subprocess.run(["openssl", "cms", "-verify", "-binary", "-inform", "DER", "-in", str(sig_path),
                        "-content", str(mud_path), "-CAfile", str(ca_pem), "-purpose", "any",
                        "-out", "/dev/null"], capture_output=True, text=True)
    err = r.stderr
    if "content verify error" in err:
        why = "content digest mismatch: the MUD file was modified after signing"
    elif "unable to get local issuer certificate" in err:
        why = "signer certificate does not chain to the trusted vendor root CA"
    else:
        why = (err.strip().splitlines() or [""])[-1]
    return r.returncode == 0, why


# ======================================================================= MUD file
def port_class(proto, port):
    """-1 = ephemeral/high port, 0 = no port concept (ICMP, ...), else the service port."""
    proto, port = np.asarray(proto), np.asarray(port)
    tcp_udp = np.isin(proto, (6, 17))
    return np.where(~tcp_udp, 0, np.where(port >= EPHEMERAL_FROM, -1, port)).astype(int)


def rules_from_packets(pk, min_support):
    key = pd.DataFrame({"p": pk.Protocol.astype(int).to_numpy(),
                        "c": port_class(pk.Protocol.to_numpy(), pk["Destination Port"].to_numpy())})
    cnt = key.value_counts()
    return sorted((int(p), int(c)) for (p, c), n in cnt.items() if n >= min_support)


def build_mud(rules, name, model):
    aces = []
    for i, (p, c) in enumerate(rules):
        m = {"ipv4": {"protocol": p}}
        if p in (6, 17):
            tag = "tcp" if p == 6 else "udp"
            m[tag] = {"destination-port": {"operator": "gte", "port": EPHEMERAL_FROM} if c == -1
                      else {"operator": "eq", "port": c}}
        aces.append({"name": f"ace{i}-frdev", "matches": m, "actions": {"forwarding": "accept"}})
    acl = "from-ipv4-" + "".join(ch for ch in model.lower() if ch.isalnum())[:20]
    return {"ietf-mud:mud": {
                "mud-version": 1, "mud-url": f"https://vendor.example/mud/{acl}.json",
                "last-update": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "cache-validity": 48, "is-supported": True, "systeminfo": f"{name} (synthetic demo profile)",
                "mfg-name": "Demo Vendor", "model-name": model,
                "mud-signature": f"https://vendor.example/mud/{acl}.p7s",
                "from-device-policy": {"access-lists": {"access-list": [{"name": acl}]}}},
            "ietf-access-control-list:acls": {"acl": [{"name": acl, "type": "ipv4-acl-type",
                                                        "aces": {"ace": aces}}]}}


def rules_from_mud(mud):
    out = set()
    for acl in mud["ietf-access-control-list:acls"]["acl"]:
        for ace in acl["aces"]["ace"]:
            m = ace["matches"]
            p = m["ipv4"]["protocol"]
            tag = {6: "tcp", 17: "udp"}.get(p)
            if tag is None:
                out.add((p, 0))
            else:
                port = m[tag]["destination-port"]
                out.add((p, -1 if port["operator"] == "gte" else port["port"]))
    return out


# ======================================================================= the gateway check
def match_fraction(pk, rules):
    p = pk.Protocol.astype(int).to_numpy()
    c = port_class(p, pk["Destination Port"].to_numpy())
    rs = {(a, b) for a, b in rules}
    ok = np.fromiter(((int(a), int(b)) in rs for a, b in zip(p, c)), dtype=bool, count=len(p))
    return float(ok.mean())


def verify_package(mud_path, sig_path, trusted_ca_pem, probation, accept, reject):
    """Returns (decision, reason, match_fraction or None)."""
    ok, why = cms_verify(mud_path, sig_path, trusted_ca_pem)
    if not ok:
        return "REJECT", f"signature check failed ({why})", None
    rules = rules_from_mud(json.loads(Path(mud_path).read_text(encoding="utf-8")))
    mf = match_fraction(probation, rules)
    if mf >= accept:
        return "ACCEPT", "signature valid, traffic matches the profile", mf
    if mf < reject:
        return "REJECT", "signature valid but traffic does not match the profile", mf
    return "ASK_ADMIN", "signature valid but traffic partly outside the profile", mf


# ======================================================================= data
def load_packets(path):
    d = pd.read_csv(path, usecols=["Timestamp", "Source MAC", "Protocol", "Destination Port"])
    d = d.dropna(subset=["Timestamp", "Source MAC"])
    for c in ("Protocol", "Destination Port"):
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    return d[d.Protocol > 0].sort_values("Timestamp")          # IP packets only


def segments(pk, seconds):
    t = pk.Timestamp.to_numpy()
    sid = ((t - t.min()) // seconds).astype(int)
    for _, g in pk.groupby(sid):
        if len(g) >= MIN_IP_PACKETS:
            yield g


def decide_all(pk, mud_path, sig_path, ca_pem, seconds, accept, reject):
    out = [verify_package(mud_path, sig_path, ca_pem, g, accept, reject) for g in segments(pk, seconds)]
    n = max(len(out), 1)
    return {"segments": len(out),
            "accept": sum(o[0] == "ACCEPT" for o in out) / n,
            "ask_admin": sum(o[0] == "ASK_ADMIN" for o in out) / n,
            "reject": sum(o[0] == "REJECT" for o in out) / n,
            "mean_match": float(np.mean([o[2] for o in out])) if out else None}


# ======================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=HERE / "output" / "dataset_windows.csv")
    ap.add_argument("--csv-dir", type=Path, default=HERE / "output" / "ThesisData" / "csv_files")
    ap.add_argument("--out-dir", type=Path, default=HERE / "output")
    ap.add_argument("--accept", type=float, default=0.95)
    ap.add_argument("--reject", type=float, default=0.80)
    ap.add_argument("--segment-seconds", type=float, default=120.0)
    ap.add_argument("--min-support", type=int, default=2)
    args = ap.parse_args()

    meta = pd.read_csv(args.dataset, usecols=["device_mac", "device_name", "use_for_id"])
    name_of = meta.groupby("device_mac").device_name.first().to_dict()
    ok_macs = set(meta[meta.use_for_id == 1].device_mac)

    # ---- packets per device (normal files) and the attack capture
    normal, attack = {}, {}
    for f in sorted(args.csv_dir.glob("*.csv")):
        pk = load_packets(f)
        if pk.empty:
            continue
        mac = pk["Source MAC"].mode().iloc[0]
        (attack if any(h in f.name.lower() for h in ATTACK_HINTS) else normal).setdefault(mac, []).append(pk)
    normal = {m: pd.concat(v).sort_values("Timestamp") for m, v in normal.items()
              if m in ok_macs and sum(len(x) for x in v) >= 500}
    attack = {m: pd.concat(v).sort_values("Timestamp") for m, v in attack.items()}
    print(f"{len(normal)} devices with a profile, attack captures for: {list(attack)}")

    demo = args.out_dir / "mud_demo"
    demo.mkdir(parents=True, exist_ok=True)
    res = {"settings": vars(args) | {"dataset": str(args.dataset), "csv_dir": str(args.csv_dir),
                                     "out_dir": str(args.out_dir)}}
    with tempfile.TemporaryDirectory() as tmp:                      # private keys never leave this folder
        tmp = Path(tmp)
        ca_key, ca_cert = make_ca("Demo Vendor Root CA")
        sg_key, sg_cert = make_signer("Demo Vendor MUD Signer", ca_key, ca_cert)
        ev_ca_key, ev_ca_cert = make_ca("Attacker Root CA")
        ev_key, ev_cert = make_signer("Attacker MUD Signer", ev_ca_key, ev_ca_cert)
        for n, o, p in (("vendor_ca", ca_cert, 0), ("signer", sg_cert, 0), ("attacker_signer", ev_cert, 0)):
            write_pem(tmp / f"{n}.pem", o)
        write_pem(tmp / "signer.key", sg_key, True)
        write_pem(tmp / "attacker_signer.key", ev_key, True)
        write_pem(demo / "vendor_ca.pem", ca_cert)                  # public root certificate only

        # ---- build + sign one package per device (profile = first 60 % of its normal packets)
        pkgs, probation = {}, {}
        for mac, pk in normal.items():
            cut = pk.Timestamp.quantile(0.6)
            lab, rest = pk[pk.Timestamp <= cut], pk[pk.Timestamp > cut + 5]
            rules = rules_from_packets(lab, args.min_support)
            base = "".join(ch if ch.isalnum() else "_" for ch in name_of[mac]).strip("_")
            mud_p, sig_p = demo / f"{base}__{mac.replace(':', '-')}.mud.json", demo / f"{base}__{mac.replace(':', '-')}.mud.json.p7s"
            mud_p.write_text(json.dumps(build_mud(rules, name_of[mac], name_of[mac]), indent=1), encoding="utf-8")
            cms_sign(mud_p, sig_p, tmp / "signer.pem", tmp / "signer.key")
            pkgs[mac] = (mud_p, sig_p, len(rules))
            probation[mac] = rest

        # ---- A) signature tests on one genuine device
        demo_mac = "b8:27:eb:d7:50:f4" if "b8:27:eb:d7:50:f4" in pkgs else next(iter(pkgs))
        mud_p, sig_p, _ = pkgs[demo_mac]
        pr = next(segments(probation[demo_mac], args.segment_seconds))
        ca_pem = tmp / "vendor_ca.pem"
        tamper_p = tmp / "tampered.mud.json"                        # add an allow-all style rule AFTER signing
        j = json.loads(mud_p.read_text(encoding="utf-8"))
        j["ietf-access-control-list:acls"]["acl"][0]["aces"]["ace"].append(
            {"name": "ace-evil", "matches": {"ipv4": {"protocol": 6}, "tcp": {"destination-port":
             {"operator": "gte", "port": 1}}}, "actions": {"forwarding": "accept"}})
        tamper_p.write_text(json.dumps(j, indent=1), encoding="utf-8")
        forged_sig = tmp / "forged.p7s"                             # attacker signs the MUD file with its OWN CA
        cms_sign(tamper_p, forged_sig, tmp / "attacker_signer.pem", tmp / "attacker_signer.key")
        cases = {"genuine package": (mud_p, sig_p),
                 "tampered MUD file, original signature": (tamper_p, sig_p),
                 "tampered MUD file, re-signed by attacker CA": (tamper_p, forged_sig)}
        res["signature_tests"] = {}
        for k, (m, s) in cases.items():
            d, why, mf = verify_package(m, s, ca_pem, pr, args.accept, args.reject)
            res["signature_tests"][k] = {"decision": d, "reason": why, "match": mf}
            print(f"[signature] {k:45s} -> {d}  ({why})")

        # ---- B) behaviour tests with VALID signatures, on real traffic
        res["behaviour_tests"] = {"genuine_device": [], "other_unit_same_type": [],
                                  "other_device_type": [], "attack_capture": []}
        for mac, (m, s, _) in pkgs.items():
            r = decide_all(probation[mac], m, s, ca_pem, args.segment_seconds, args.accept, args.reject)
            res["behaviour_tests"]["genuine_device"].append({"device": name_of[mac], "mac": mac, **r})
            for omac, opk in probation.items():
                if omac == mac:
                    continue
                kind = "other_unit_same_type" if device_type(name_of[omac]) == device_type(name_of[mac]) \
                    else "other_device_type"
                r = decide_all(opk, m, s, ca_pem, args.segment_seconds, args.accept, args.reject)
                res["behaviour_tests"][kind].append({"claimed": name_of[mac], "actual": name_of[omac],
                                                     "claimed_mac": mac, "actual_mac": omac, **r})
            if mac in attack:
                r = decide_all(attack[mac], m, s, ca_pem, args.segment_seconds, args.accept, args.reject)
                res["behaviour_tests"]["attack_capture"].append({"device": name_of[mac], "mac": mac, **r})
        res["profile_sizes"] = {name_of[m]: v[2] for m, v in pkgs.items()}

    (args.out_dir / "mud_verify.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")

    # ---- readable summary
    def agg(rows):
        w = np.array([r["segments"] for r in rows], float)
        if not len(rows) or w.sum() == 0:
            return None
        f = lambda k: float(np.average([r[k] for r in rows], weights=w))
        return {"pairs": len(rows), "segments": int(w.sum()), "accept": f("accept"),
                "ask_admin": f("ask_admin"), "reject": f("reject")}

    L = ["# Step 6: MUD (RFC 8520 style) profile + signature check", "",
         "Synthetic vendor profiles built from your own captures; the signature code is real (openssl CMS).",
         f"Thresholds: match >= {args.accept} -> ACCEPT, match < {args.reject} -> REJECT, otherwise ASK_ADMIN. "
         f"Probation segment = {args.segment_seconds:.0f} s of traffic.", "",
         "## A) Signature tests", "", "| case | decision | reason |", "|---|---|---|"]
    for k, v in res["signature_tests"].items():
        L.append(f"| {k} | {v['decision']} | {v['reason']} |")
    L += ["", "## B) Behaviour tests (signature valid, traffic compared with the profile)", "",
          "Share of probation segments per decision, weighted by number of segments.", "",
          "| traffic shown to the profile | device pairs | segments | ACCEPT | ASK_ADMIN | REJECT |", "|---|---|---|---|---|---|"]
    labels = {"genuine_device": "the device itself (later 40% of its traffic)",
              "other_unit_same_type": "another unit of the same device type",
              "other_device_type": "a device of a different type (impersonation)",
              "attack_capture": "the attack capture of the same device"}
    for k, lab in labels.items():
        a = agg(res["behaviour_tests"][k])
        L.append(f"| {lab} | {a['pairs']} | {a['segments']} | {a['accept']:.1%} | {a['ask_admin']:.1%} | {a['reject']:.1%} |"
                 if a else f"| {lab} | 0 | 0 | - | - | - |")
    L += ["", "## Genuine device, per device", "", "| device | segments | ACCEPT | ASK_ADMIN | REJECT | rules in profile |", "|---|---|---|---|---|---|"]
    skipped = []
    for r in res["behaviour_tests"]["genuine_device"]:
        if r["segments"] == 0:
            skipped.append(r["device"])
            continue
        L.append(f"| {r['device']} ({r['mac']}) | {r['segments']} | {r['accept']:.0%} | {r['ask_admin']:.0%} | "
                 f"{r['reject']:.0%} | {res['profile_sizes'][r['device']]} |")
    if skipped:
        L += ["", f"No probation segment long enough (>= {MIN_IP_PACKETS} IP packets) for: {', '.join(skipped)}."]
    for r in res["behaviour_tests"]["attack_capture"]:
        L += ["", f"Attack capture of {r['device']}: {r['segments']} segments, ACCEPT {r['accept']:.0%}, "
                  f"ASK_ADMIN {r['ask_admin']:.0%}, REJECT {r['reject']:.0%}, mean match {r['mean_match']:.3f}"]
    (args.out_dir / "mud_verify.md").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
