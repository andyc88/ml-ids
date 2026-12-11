"""Score live flows with the trained model and raise alerts.

Two detection layers:
  1. ML (per flow): the Random Forest from train.py gives P(attack) = share of
     trees voting "attack". Alert if P >= threshold.
  2. Scan rule (across flows): one source sending tiny, data-less TCP probes to
     many different ports within a few seconds = port scan. A single scan probe
     looks like an ordinary failed connection, so no per-flow model can see this
     pattern; it only appears when flows are grouped by source.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass

import joblib
import pandas as pd

from ml_ids.features import extract

DEFAULT_MODEL = "models/model.joblib"
DEFAULT_LOG = "logs/alerts.log"


@dataclass
class Alert:
    flow: object
    probability: float = 0.0
    kind: str = "ML"           # "ML" (per-flow model) or "SCAN" (rule layer)
    ports: int = 0             # SCAN only: distinct ports probed in the window
    window: float = 0.0

    def line(self) -> str:
        f = self.flow
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.start))
        if self.kind == "SCAN":
            return (f"{stamp}  SCAN ALERT  {f.src} probed {self.ports} different ports "
                    f"on {f.dst} within {self.window:.0f} s (port scan)")
        return (f"{stamp}  ALERT {self.probability:4.0%}  {f.process:<18} "
                f"{f.src}:{f.sport} -> {f.dst}:{f.dport} {f.proto}  "
                f"{f.total_pkts} pkts  {f.total_bytes} B  {f.duration:.2f} s  "
                f"SYN={f.syn} RST={f.rst}")


class ScanTracker:
    """Rule layer: count distinct destination ports per source in a sliding window."""

    def __init__(self, min_ports: int = 20, window: float = 10.0):
        self.min_ports = min_ports
        self.window = window
        self.probes: dict[str, deque] = defaultdict(deque)   # src -> (time, port)
        self.last_alert: dict[str, float] = {}

    @staticmethod
    def is_probe(flow) -> bool:
        """A scan probe: TCP, at most 3 packets, no data in either direction."""
        return (flow.proto == "TCP" and flow.total_pkts <= 3
                and flow.fwd_payload == 0 and flow.bwd_payload == 0)

    def add(self, flow) -> int | None:
        """Record a flow. Returns the distinct-port count if this source just crossed
        the threshold (at most one alert per source per window, to avoid spam)."""
        if not self.is_probe(flow):
            return None
        q = self.probes[flow.src]
        q.append((flow.start, flow.dport))
        while q and flow.start - q[0][0] > self.window:
            q.popleft()
        ports = len({port for _, port in q})
        recent = flow.start - self.last_alert.get(flow.src, float("-inf")) < self.window
        if ports >= self.min_ports and not recent:
            self.last_alert[flow.src] = flow.start
            return ports
        return None


class Detector:
    def __init__(self, model_path: str = DEFAULT_MODEL, threshold: float = 0.8,
                 log_path: str = DEFAULT_LOG, scan_ports: int = 20, scan_window: float = 10.0):
        if not os.path.exists(model_path):
            raise SystemExit(f"No model at {model_path}. Run: python -m ml_ids.train")
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        # Scoring one flow at a time: threads cost more than they save, so use one.
        self.model.n_jobs = 1
        self.features = bundle["features"]   # column order the model was trained on
        self.threshold = threshold
        self.log_path = log_path
        self.scans = ScanTracker(scan_ports, scan_window)
        self.flows_scored = 0
        self.alerts = 0          # ML alerts
        self.scan_alerts = 0     # rule-layer alerts
        self.last_probability = 0.0
        self.started = time.time()

    def score(self, flow) -> float:
        """Probability (0-1) that this flow is an attack."""
        row = pd.DataFrame([extract(flow)], columns=self.features)
        return float(self.model.predict_proba(row)[0, 1])

    def _log(self, alert: Alert) -> None:
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as log:
            log.write(alert.line() + "\n")

    def check(self, flow) -> Alert | None:
        """ML layer: score a flow; log and return an Alert if it crosses the threshold."""
        self.flows_scored += 1
        p = self.score(flow)
        self.last_probability = p
        if p < self.threshold:
            return None
        self.alerts += 1
        alert = Alert(flow, p)
        self._log(alert)
        return alert

    def check_scan(self, flow) -> Alert | None:
        """Rule layer: return a SCAN alert when one source probes many ports quickly."""
        ports = self.scans.add(flow)
        if ports is None:
            return None
        self.scan_alerts += 1
        alert = Alert(flow, kind="SCAN", ports=ports, window=self.scans.window)
        self._log(alert)
        return alert

    def summary(self) -> str:
        """Run totals, including false-alert rate for the report."""
        hours = (time.time() - self.started) / 3600
        rate = self.alerts / hours if hours > 0 else 0.0
        return (f"Ran {hours * 60:.1f} min | {self.flows_scored:,} flows scored | "
                f"{self.alerts:,} ML alerts ({rate:.1f}/hour, threshold {self.threshold:.0%}) | "
                f"{self.scan_alerts:,} scan alerts")
