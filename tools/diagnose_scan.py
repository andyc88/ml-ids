"""Find why live port-scan flows score low: compare them with CICIDS2017 PortScan rows.

Run from the repo root:
    python tools/diagnose_scan.py

Prints, for each of the 14 features, what real CICIDS2017 PortScan flows look
like next to what our flow builder produces for the same scan packet pair
(SYN -> RST/ACK). Then scores a few variants of our scan flow with the trained
model, to show which difference moves the probability.
"""

from __future__ import annotations

import argparse
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_ids.features import FEATURES, extract  # noqa: E402
from ml_ids.flows import ACK, RST, SYN, FlowTable, PacketRecord  # noqa: E402

DEFAULT_CSV = "data/MachineLearningCVE/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"


def our_scan_flow(dur_us: float = 50, bwd_payload: int = 0, flags: bool = True,
                  reply: bool = True) -> dict:
    """The flow our tool builds for one probe of an nmap SYN scan."""
    t = FlowTable()
    syn = PacketRecord(0.0, "10.0.0.9", "10.0.0.1", 40000, 22, "TCP", 60,
                       SYN if flags else 0, payload=0)
    flow = t.add(syn)
    if reply:
        rst = PacketRecord(dur_us / 1e6, "10.0.0.1", "10.0.0.9", 22, 40000, "TCP", 60,
                           (RST | ACK) if flags else ACK, payload=bwd_payload)
        flow = t.add(rst)
    return extract(flow or t.flush()[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--model", default="models/model.joblib")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, encoding_errors="replace", low_memory=False)
    df.columns = df.columns.str.strip()
    scan = df[df["Label"].str.strip() == "PortScan"][FEATURES].apply(pd.to_numeric, errors="coerce")
    scan = scan.replace([float("inf"), float("-inf")], float("nan")).dropna()

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:,.1f}")
    print(f"CICIDS2017 PortScan rows: {len(scan):,}\n")
    table = pd.DataFrame({
        "dataset p10": scan.quantile(0.10),
        "dataset median": scan.median(),
        "dataset p90": scan.quantile(0.90),
        "share zero": (scan == 0).mean(),
        "OUR scan flow": pd.Series(our_scan_flow()),
    })
    print(table.to_string())

    bundle = joblib.load(args.model)
    model, model_features = bundle["model"], bundle["features"]
    model.n_jobs = 1
    print(f"\nModel uses {len(model_features)} features")
    variants = {
        "ours as built (SYN, RST, 50 us)": {},
        "duration 0 us": {"dur_us": 0},
        "duration 2,000 us": {"dur_us": 2000},
        "reply carries 6 bytes payload": {"bwd_payload": 6},
        "no SYN/RST flags counted": {"flags": False},
        "no flags + 6 bytes payload": {"flags": False, "bwd_payload": 6},
        "no reply (1 packet)": {"reply": False},
    }
    print("\nModel P(attack) for variants of our scan flow:")
    for name, kw in variants.items():
        row = pd.DataFrame([our_scan_flow(**kw)], columns=model_features)
        print(f"  {name:<34} {model.predict_proba(row)[0, 1]:6.0%}")

    # Also score real dataset PortScan rows, as a sanity check on the model.
    sample = scan.dropna().sample(min(2000, len(scan)), random_state=0)
    caught = (model.predict_proba(sample[model_features])[:, 1] >= 0.8).mean()
    print(f"\nReal dataset PortScan rows scored >= 80%: {caught:.0%}")


if __name__ == "__main__":
    main()
