"""Live packet capture with scapy.

On Windows this needs:
  - Npcap installed (https://npcap.com), and
  - the terminal run as Administrator.

Only header fields are read. Payloads are ignored (they are usually
encrypted anyway, and the detector does not need them).
"""

from __future__ import annotations

import ctypes
import os
import queue

from ml_ids.flows import PacketRecord


def is_admin() -> bool:
    try:
        return os.geteuid() == 0                          # Linux / macOS
    except AttributeError:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())  # Windows


def to_record(pkt) -> PacketRecord | None:
    """Turn a scapy packet into a PacketRecord. Returns None for non-TCP/UDP."""
    from scapy.layers.inet import IP, TCP, UDP
    from scapy.layers.inet6 import IPv6

    ip = pkt.getlayer(IP) or pkt.getlayer(IPv6)
    if ip is None:
        return None
    if pkt.haslayer(TCP):
        l4, proto, flags = pkt[TCP], "TCP", int(pkt[TCP].flags)
    elif pkt.haslayer(UDP):
        l4, proto, flags = pkt[UDP], "UDP", 0
    else:
        return None
    return PacketRecord(
        ts=float(pkt.time), src=ip.src, dst=ip.dst,
        sport=int(l4.sport), dport=int(l4.dport),
        proto=proto, length=len(pkt), flags=flags,
        payload=payload_bytes(ip, l4, proto),
    )


def payload_bytes(ip, l4, proto: str) -> int:
    """Data bytes after the TCP/UDP header, which is what CICIDS2017 counts.

    Computed from the header length fields rather than len(l4.payload), because
    Ethernet pads tiny frames (like an empty SYN) up to 60 bytes and scapy would
    count that padding as data.
    """
    try:
        if proto == "UDP":
            return max(int(l4.len) - 8, 0)
        ip_data = int(ip.len) - int(ip.ihl) * 4 if ip.version == 4 else int(ip.plen)
        return max(ip_data - int(l4.dataofs) * 4, 0)
    except (TypeError, AttributeError):
        return len(l4.payload)


def start_capture(out: "queue.Queue[PacketRecord]", iface: str | None = None):
    """Start sniffing in a background thread. Records are put on `out`.

    Returns the AsyncSniffer so the caller can .stop() it.
    """
    import sys

    from scapy.all import AsyncSniffer

    # On macOS, scapy's BPF socket processes a buffered burst of packets
    # recursively. A full-speed nmap scan (~2,000 packets in 0.06 s) exceeded
    # Python's default recursion limit of 1,000 and killed the capture thread.
    # Python 3.12+ keeps Python-to-Python calls off the C stack, so a higher
    # limit is safe.
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 100_000))

    def handle(pkt):
        rec = to_record(pkt)
        if rec is not None:
            out.put(rec)

    # No BPF filter: it needs libpcap, and to_record() already drops non-TCP/UDP.
    sniffer = AsyncSniffer(iface=iface, prn=handle, store=False)
    sniffer.start()
    return sniffer
