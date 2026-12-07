"""Entry point: capture -> flows -> (detect) -> output.

Phase 2 (now): prints each finished flow.
Phase 5 (later): passes each flow's features to the detector and raises alerts.

Run from the repo root, in a terminal opened as Administrator:
    python -m ml_ids.main
"""

from __future__ import annotations

import argparse
import queue
import sys
import time

from ml_ids.capture import is_admin, start_capture
from ml_ids.flows import FlowTable
from ml_ids.process_map import ProcessMap


def main() -> None:
    parser = argparse.ArgumentParser(description="Live network flow monitor")
    parser.add_argument("--iface", help="network interface (default: scapy's default)")
    parser.add_argument("--idle", type=float, default=60.0, help="idle timeout in seconds")
    args = parser.parse_args()

    if not is_admin():
        sys.exit("Run this terminal as Administrator (packet capture needs it).")

    packets: queue.Queue = queue.Queue()
    table = FlowTable(idle_timeout=args.idle)
    procs = ProcessMap()

    def emit(flow) -> None:
        flow.process = procs.label(flow)
        print(flow.summary())
        # Phase 5: features.extract(flow) -> detector.score(...) -> alerts

    sniffer = start_capture(packets, iface=args.iface)
    print("Capturing... Ctrl+C to stop.")
    try:
        while True:
            try:
                pkt = packets.get(timeout=1.0)
                finished = table.add(pkt)
                if finished:
                    emit(finished)
            except queue.Empty:
                if not sniffer.running:
                    sys.exit(f"Capture stopped: {sniffer.exception or 'unknown error'} "
                             "(is Npcap installed?)")
            for flow in table.expire(time.time()):
                emit(flow)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            sniffer.stop()
        except Exception:
            pass  # already stopped, or capture failed (reported above)
        for flow in table.flush():
            emit(flow)


if __name__ == "__main__":
    main()
