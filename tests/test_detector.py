import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ml_ids.detector import Detector
from ml_ids.features import FEATURES
from ml_ids.flows import ACK, RST, SYN, FlowTable, PacketRecord


def tiny_model(path):
    """Train a toy model where only packet count matters: < 3 packets = attack."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({f: rng.uniform(0, 1e5, 400) for f in FEATURES})
    X["Total Fwd Packets"] = np.r_[rng.integers(1, 3, 200), rng.integers(10, 1000, 200)]
    y = [1] * 200 + [0] * 200
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)
    joblib.dump({"model": model, "features": FEATURES}, path)


def test_scan_flow_alerts_and_big_flow_does_not(tmp_path):
    tiny_model(tmp_path / "m.joblib")
    log = tmp_path / "alerts.log"
    d = Detector(str(tmp_path / "m.joblib"), threshold=0.8, log_path=str(log))

    t = FlowTable()
    t.add(PacketRecord(0.0, "10.0.0.9", "10.0.0.1", 40000, 22, "TCP", 1, SYN))
    scan = t.add(PacketRecord(0.000001, "10.0.0.1", "10.0.0.9", 22, 40000, "TCP", 1, RST | ACK))
    for i in range(500):
        t.add(PacketRecord(i * 0.01, "10.0.0.1", "1.1.1.1", 5000, 443, "TCP", 1400, ACK))
    big = t.flush()[0]
    scan.process = big.process = "test"

    assert d.check(scan) is not None
    assert d.check(big) is None
    assert d.flows_scored == 2 and d.alerts == 1
    assert log.read_text().count("ALERT") == 1


def test_scan_rule_fires_once_for_many_ports(tmp_path):
    tiny_model(tmp_path / "m.joblib")
    d = Detector(str(tmp_path / "m.joblib"), log_path=str(tmp_path / "a.log"),
                 scan_ports=20, scan_window=10)
    t = FlowTable()
    alerts = []
    for port in range(1, 101):                       # 100 probes in 0.1 s
        t.add(PacketRecord(port * 0.001, "10.0.0.9", "10.0.0.1", 40000, port, "TCP", 60, SYN))
        flow = t.add(PacketRecord(port * 0.001 + 0.00005, "10.0.0.1", "10.0.0.9", port, 40000,
                                  "TCP", 60, RST | ACK))
        alerts.append(d.check_scan(flow))
    fired = [a for a in alerts if a]
    assert len(fired) == 1 and fired[0].ports == 20   # alerts at the 20th port, then quiet
    assert d.scan_alerts == 1


def test_scan_rule_ignores_normal_connections(tmp_path):
    tiny_model(tmp_path / "m.joblib")
    d = Detector(str(tmp_path / "m.joblib"), log_path=str(tmp_path / "a.log"))
    t = FlowTable()
    for i in range(50):                              # 50 web connections with data, port 443
        t.add(PacketRecord(i, "10.0.0.1", "1.1.1.1", 50000 + i, 443, "TCP", 60, SYN))
        t.add(PacketRecord(i + 0.1, "10.0.0.1", "1.1.1.1", 50000 + i, 443, "TCP", 600, ACK, payload=540))
        flow = t.add(PacketRecord(i + 0.2, "1.1.1.1", "10.0.0.1", 443, 50000 + i, "TCP", 60, RST))
        assert d.check_scan(flow) is None
