"""Turn a finished flow into a row of numbers for the model.

Column names match the CICIDS2017 MachineLearningCSV columns (after stripping
the leading spaces), so the same columns can be pulled from the dataset for
training. Only features we can compute ourselves from live flows are used.

Notes for the report (feature mismatch):
  - CICIDS2017 was built with CICFlowMeter, whose timeouts and flag counting
    differ slightly from ours, so values will not match exactly.
  - Flow Duration is in MICROSECONDS in CICIDS2017; we convert to match.
  - Length features count PAYLOAD bytes only (no headers), as CICFlowMeter
    does. Using full packet size made a port scan's empty SYN/RST packets look
    like ~60-byte data packets, and the model missed the scan.
  - Destination port and IP addresses are left out on purpose: they let the
    model memorize the dataset instead of learning traffic shape.
"""

from __future__ import annotations

from statistics import mean

FEATURES = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "SYN Flag Count",
    "FIN Flag Count",
    "RST Flag Count",
    "ACK Flag Count",
    "PSH Flag Count",
]


# The model is trained WITHOUT the TCP flag counts. In CICIDS2017 they are wrong:
# every PortScan row (a SYN scan) has SYN Flag Count = 0 and PSH Flag Count = 1.
# Our flow builder counts flags correctly, so a live scan (SYN=1, RST=1) looked
# unlike any training attack and scored ~4%. Without the flag columns: ~97%.
# See tools/diagnose_scan.py. Train with --keep-flags to reproduce the problem.
MODEL_FEATURES = [f for f in FEATURES if not f.endswith("Flag Count")]


def extract(flow) -> dict[str, float]:
    dur_s = flow.duration
    rate_base = dur_s if dur_s > 0 else 1e-6  # avoid divide-by-zero on 1-packet flows
    return {
        "Flow Duration": dur_s * 1_000_000,
        "Total Fwd Packets": flow.fwd_pkts,
        "Total Backward Packets": flow.bwd_pkts,
        "Total Length of Fwd Packets": flow.fwd_payload,
        "Total Length of Bwd Packets": flow.bwd_payload,
        "Fwd Packet Length Mean": mean(flow.fwd_lengths) if flow.fwd_lengths else 0.0,
        "Bwd Packet Length Mean": mean(flow.bwd_lengths) if flow.bwd_lengths else 0.0,
        "Flow Bytes/s": (flow.fwd_payload + flow.bwd_payload) / rate_base,
        "Flow Packets/s": flow.total_pkts / rate_base,
        "SYN Flag Count": flow.syn,
        "FIN Flag Count": flow.fin,
        "RST Flag Count": flow.rst,
        "ACK Flag Count": flow.ack,
        "PSH Flag Count": flow.psh,
    }
