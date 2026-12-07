from ml_ids.flows import ACK, FIN, RST, SYN, FlowTable, PacketRecord


def pkt(ts, src, sport, dst, dport, length=60, flags=0, proto="TCP"):
    return PacketRecord(ts, src, dst, sport, dport, proto, length, flags)


def test_both_directions_are_one_flow():
    t = FlowTable()
    t.add(pkt(0.0, "10.0.0.1", 5000, "1.1.1.1", 443, flags=SYN))
    t.add(pkt(0.1, "1.1.1.1", 443, "10.0.0.1", 5000, flags=SYN | ACK))
    t.add(pkt(0.2, "10.0.0.1", 5000, "1.1.1.1", 443, length=500, flags=ACK))
    assert len(t.active) == 1
    f = next(iter(t.active.values()))
    assert (f.src, f.dport) == ("10.0.0.1", 443)  # initiator is forward
    assert (f.fwd_pkts, f.bwd_pkts) == (2, 1)
    assert f.fwd_bytes == 560
    assert f.syn == 2


def test_fin_from_both_sides_closes_flow():
    t = FlowTable()
    t.add(pkt(0.0, "10.0.0.1", 5000, "1.1.1.1", 443, flags=SYN))
    assert t.add(pkt(1.0, "10.0.0.1", 5000, "1.1.1.1", 443, flags=FIN | ACK)) is None
    done = t.add(pkt(1.1, "1.1.1.1", 443, "10.0.0.1", 5000, flags=FIN | ACK))
    assert done is not None and done.duration == 1.1
    assert not t.active


def test_trailing_ack_after_close_is_not_a_new_flow():
    t = FlowTable()
    t.add(pkt(0.0, "10.0.0.1", 5000, "1.1.1.1", 443, flags=SYN))
    t.add(pkt(1.0, "10.0.0.1", 5000, "1.1.1.1", 443, flags=FIN | ACK))
    t.add(pkt(1.1, "1.1.1.1", 443, "10.0.0.1", 5000, flags=FIN | ACK))
    assert t.add(pkt(1.2, "10.0.0.1", 5000, "1.1.1.1", 443, flags=ACK)) is None
    assert not t.active  # final ACK absorbed, no fake flow


def test_new_syn_on_reused_port_starts_new_flow():
    t = FlowTable()
    t.add(pkt(0.0, "10.0.0.9", 40000, "10.0.0.1", 22, flags=SYN))
    t.add(pkt(0.1, "10.0.0.1", 22, "10.0.0.9", 40000, flags=RST | ACK))
    t.add(pkt(0.5, "10.0.0.9", 40000, "10.0.0.1", 22, flags=SYN))
    assert len(t.active) == 1


def test_rst_closes_flow():
    t = FlowTable()
    t.add(pkt(0.0, "10.0.0.9", 40000, "10.0.0.1", 22, flags=SYN))
    done = t.add(pkt(0.01, "10.0.0.1", 22, "10.0.0.9", 40000, flags=RST | ACK))
    assert done is not None and done.total_pkts == 2


def test_idle_flow_expires():
    t = FlowTable(idle_timeout=60)
    t.add(pkt(0.0, "10.0.0.1", 5353, "224.0.0.251", 5353, proto="UDP"))
    assert t.expire(now=30) == []
    assert len(t.expire(now=61)) == 1


def test_port_scan_makes_one_flow_per_port():
    t = FlowTable()
    for port in range(1, 101):
        t.add(pkt(port * 0.001, "10.0.0.9", 40000, "10.0.0.1", port, flags=SYN))
    assert len(t.active) == 100
