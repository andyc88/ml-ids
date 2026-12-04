from ml_ids.features import FEATURES, extract
from ml_ids.flows import ACK, SYN, FlowTable, PacketRecord


def test_features_have_all_columns_and_right_values():
    t = FlowTable()
    t.add(PacketRecord(0.0, "10.0.0.1", "1.1.1.1", 5000, 443, "TCP", 100, SYN))
    t.add(PacketRecord(2.0, "1.1.1.1", "10.0.0.1", 443, 5000, "TCP", 300, SYN | ACK))
    flow = t.flush()[0]
    row = extract(flow)

    assert list(row) == FEATURES
    assert row["Flow Duration"] == 2_000_000          # microseconds
    assert row["Total Fwd Packets"] == 1
    assert row["Total Backward Packets"] == 1
    assert row["Flow Bytes/s"] == 200                 # 400 bytes / 2 s
    assert row["SYN Flag Count"] == 2


def test_single_packet_flow_does_not_divide_by_zero():
    t = FlowTable()
    t.add(PacketRecord(5.0, "10.0.0.9", "10.0.0.1", 40000, 22, "TCP", 60, SYN))
    row = extract(t.flush()[0])
    assert row["Flow Duration"] == 0
    assert row["Flow Packets/s"] > 0
