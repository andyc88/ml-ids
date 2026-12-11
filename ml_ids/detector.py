"""Score live flows with the trained model and raise alerts.

The model was trained once, offline, by train.py and saved to
models/model.joblib. This module loads it and, for each finished flow:
  1. turns the flow into the same feature row used in training,
  2. asks the Random Forest for P(attack) = share of trees voting "attack",
  3. raises an alert if that probability is at or above the threshold.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import joblib
import pandas as pd

from ml_ids.features import extract

DEFAULT_MODEL = "models/model.joblib"
DEFAULT_LOG = "logs/alerts.log"


@dataclass
class Alert:
    flow: object
    probability: float

    def line(self) -> str:
        f = self.flow
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.start))
        return (f"{stamp}  ALERT {self.probability:4.0%}  {f.process:<18} "
                f"{f.src}:{f.sport} -> {f.dst}:{f.dport} {f.proto}  "
                f"{f.total_pkts} pkts  {f.total_bytes} B  {f.duration:.2f} s  "
                f"SYN={f.syn} RST={f.rst}")


class Detector:
    def __init__(self, model_path: str = DEFAULT_MODEL, threshold: float = 0.8,
                 log_path: str = DEFAULT_LOG):
        if not os.path.exists(model_path):
            raise SystemExit(f"No model at {model_path}. Run: python -m ml_ids.train")
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        # Scoring one flow at a time: threads cost more than they save, so use one.
        self.model.n_jobs = 1
        self.features = bundle["features"]   # column order the model was trained on
        self.threshold = threshold
        self.log_path = log_path
        self.flows_scored = 0
        self.alerts = 0
        self.last_probability = 0.0
        self.started = time.time()

    def score(self, flow) -> float:
        """Probability (0-1) that this flow is an attack."""
        row = pd.DataFrame([extract(flow)], columns=self.features)
        return float(self.model.predict_proba(row)[0, 1])

    def check(self, flow) -> Alert | None:
        """Score a flow; log and return an Alert if it crosses the threshold."""
        self.flows_scored += 1
        p = self.score(flow)
        self.last_probability = p
        if p < self.threshold:
            return None
        self.alerts += 1
        alert = Alert(flow, p)
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as log:
            log.write(alert.line() + "\n")
        return alert

    def summary(self) -> str:
        """Run totals, including false-alert rate for the report."""
        hours = (time.time() - self.started) / 3600
        rate = self.alerts / hours if hours > 0 else 0.0
        return (f"Ran {hours * 60:.1f} min | {self.flows_scored:,} flows scored | "
                f"{self.alerts:,} alerts | {rate:.1f} alerts/hour | "
                f"threshold {self.threshold:.0%}")
