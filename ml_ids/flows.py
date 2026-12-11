"""Group packets into bidirectional flows keyed by the 5-tuple.

A flow is one conversation between two endpoints. Packets in both directions
belong to the same flow. The side that sent the first packet is the
"forward" direction (the initiator); replies are "backward".

A flow is finished when:
  - an RST is seen,
  - both sides have sent a FIN,
  - no packet arrives for IDLE_TIMEOUT seconds, or
  - it has been open longer than ACTIVE_TIMEOUT seconds (long-lived flows are
    cut into chunks so they still get scored).
"""

from __future__ import annotations

from dataclasses import dataclass, field

IDLE_TIMEOUT = 60.0     # seconds with no packets -> flow is finished
ACTIVE_TIMEOUT = 120.0  # max flow length before it is cut and scored
CLOSE_LINGER = 2.0      # seconds to ignore stray packets after a flow closes

# TCP flag bits (as in the TCP header)
FIN, SYN, RST, PSH, ACK, URG = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20


@dataclass(frozen=True)
class PacketRecord:
    """The header fields we keep from one packet. Payloads are never stored."""
    ts: float          # capture time, seconds
    src: str
    dst: str
    sport: int
    dport: int
    proto: str         # "TCP" or "UDP"
    length: int        # bytes on the wire (headers included)
    flags: int = 0     # TCP flag bits, 0 for UDP
    payload: int = 0   # bytes of data after the TCP/UDP header (what CICIDS2017 counts)


def flow_key(p: PacketRecord) -> tuple:
    """Same key for both directions of a conversation."""
    a, b = (p.src, p.sport), (p.dst, p.dport)
    return (min(a, b), max(a, b), p.proto)


@dataclass
class Flow:
    src: str            # initiator
    sport: int
    dst: str            # responder
    dport: int
    proto: str
    start: float
    last: float
    fwd_pkts: int = 0
    bwd_pkts: int = 0
    fwd_bytes: int = 0      # wire bytes, for display
    bwd_bytes: int = 0
    fwd_payload: int = 0    # payload bytes, for the model
    bwd_payload: int = 0
    syn: int = 0
    fin: int = 0
    rst: int = 0
    ack: int = 0
    psh: int = 0
    fwd_fin: bool = False
    bwd_fin: bool = False
    process: str = "?"  # filled in by process_map
    fwd_lengths: list = field(default_factory=list)  # payload size of each packet
    bwd_lengths: list = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.last - self.start

    @property
    def total_pkts(self) -> int:
        return self.fwd_pkts + self.bwd_pkts

    @property
    def total_bytes(self) -> int:
        return self.fwd_bytes + self.bwd_bytes

    def add(self, p: PacketRecord) -> None:
        forward = (p.src, p.sport) == (self.src, self.sport)
        if forward:
            self.fwd_pkts += 1
            self.fwd_bytes += p.length
            self.fwd_payload += p.payload
            self.fwd_lengths.append(p.payload)
        else:
            self.bwd_pkts += 1
            self.bwd_bytes += p.length
            self.bwd_payload += p.payload
            self.bwd_lengths.append(p.payload)
        self.last = max(self.last, p.ts)

        f = p.flags
        self.syn += bool(f & SYN)
        self.fin += bool(f & FIN)
        self.rst += bool(f & RST)
        self.ack += bool(f & ACK)
        self.psh += bool(f & PSH)
        if f & FIN:
            if forward:
                self.fwd_fin = True
            else:
                self.bwd_fin = True

    @property
    def closed(self) -> bool:
        return self.rst > 0 or (self.fwd_fin and self.bwd_fin)

    def summary(self) -> str:
        return (f"{self.process:<18} {self.src}:{self.sport} -> {self.dst}:{self.dport} "
                f"{self.proto}  {self.total_pkts} pkts  {self.total_bytes / 1024:.1f} KB  "
                f"{self.duration:.2f} s  SYN={self.syn} RST={self.rst}")


class FlowTable:
    """Holds active flows; returns flows as they finish."""

    def __init__(self, idle_timeout: float = IDLE_TIMEOUT,
                 active_timeout: float = ACTIVE_TIMEOUT):
        self.idle_timeout = idle_timeout
        self.active_timeout = active_timeout
        self.active: dict[tuple, Flow] = {}
        # Keys of flows that just closed. Stray packets after a close (the last
        # ACK after FIN, a repeated RST) are dropped instead of starting a fake
        # new flow.
        self.closed_at: dict[tuple, float] = {}

    def add(self, p: PacketRecord) -> Flow | None:
        """Add a packet. Returns the flow if this packet finished it."""
        key = flow_key(p)
        flow = self.active.get(key)
        if flow is None:
            new_connection = (p.flags & SYN) and not (p.flags & ACK)
            closed = self.closed_at.get(key)
            if closed is not None and p.ts - closed < CLOSE_LINGER and not new_connection:
                return None  # leftover packet from a finished flow
            flow = Flow(p.src, p.sport, p.dst, p.dport, p.proto, start=p.ts, last=p.ts)
            self.active[key] = flow
        flow.add(p)
        if flow.closed:
            self.closed_at[key] = p.ts
            return self.active.pop(key)
        return None

    def expire(self, now: float) -> list[Flow]:
        """Remove and return flows that went idle or ran too long."""
        self.closed_at = {k: t for k, t in self.closed_at.items()
                          if now - t < CLOSE_LINGER}
        done = [k for k, f in self.active.items()
                if now - f.last > self.idle_timeout
                or f.duration > self.active_timeout]
        return [self.active.pop(k) for k in done]

    def flush(self) -> list[Flow]:
        """Return every remaining flow (used on shutdown)."""
        flows = list(self.active.values())
        self.active.clear()
        return flows
