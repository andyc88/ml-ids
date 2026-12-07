"""Map a local port to the process that owns it, using psutil.

scapy sees packets but not which app sent them. psutil asks the OS which
process owns each open socket, so an alert can name the program.

The socket table is cached and refreshed at most every REFRESH seconds,
because listing all connections on every packet would be too slow.
"""

from __future__ import annotations

import time

import psutil

REFRESH = 2.0


class ProcessMap:
    def __init__(self):
        self._ports: dict[int, str] = {}
        self._updated = 0.0

    def _refresh(self) -> None:
        ports: dict[int, str] = {}
        names: dict[int, str] = {}
        try:
            conns = psutil.net_connections(kind="inet")
        except psutil.AccessDenied:
            return  # needs admin on some systems; keep the old table
        for c in conns:
            if not c.laddr or c.pid is None:
                continue
            if c.pid not in names:
                try:
                    names[c.pid] = psutil.Process(c.pid).name()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    names[c.pid] = f"pid {c.pid}"
            ports[c.laddr.port] = names[c.pid]
        self._ports = ports
        self._updated = time.time()

    def lookup(self, port: int) -> str | None:
        if time.time() - self._updated > REFRESH:
            self._refresh()
        return self._ports.get(port)

    def label(self, flow) -> str:
        """Best guess at the app behind a flow: check either side's port."""
        return self.lookup(flow.sport) or self.lookup(flow.dport) or "?"
