"""Entry point: capture -> flows -> detector -> alerts.

Run from the repo root with admin rights:
    Windows (Administrator terminal):  python -m ml_ids.main
    macOS:                             sudo .venv/bin/python -m ml_ids.main

Options:
    --threshold 0.9   alert only when >= 90% of trees vote "attack"
    --show-all        also print every benign flow (default: alerts only)
    --no-detect       just print flows, no model (Phase 2 behaviour)
    --scan-ports 20   scan rule: alert when one source probes >= 20 ports ...
    --scan-window 10  ... within 10 seconds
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
    parser = argparse.ArgumentParser(description="Live ML network intrusion detector")
    parser.add_argument("--iface", help="network interface (default: scapy's default)")
    parser.add_argument("--idle", type=float, default=60.0, help="idle timeout in seconds")
    parser.add_argument("--threshold", type=float, default=0.8,
                        help="alert when P(attack) >= this (0-1)")
    parser.add_argument("--model", default="models/model.joblib")
    parser.add_argument("--scan-ports", type=int, default=20,
                        help="scan rule: distinct ports from one source that trigger a SCAN alert")
    parser.add_argument("--scan-window", type=float, default=10.0,
                        help="scan rule: time window in seconds")
    parser.add_argument("--show-all", action="store_true", help="print benign flows too")
    parser.add_argument("--no-detect", action="store_true", help="print flows only, no model")
    args = parser.parse_args()

    if not is_admin():
        sys.exit("Run with admin rights (Administrator terminal on Windows, sudo on macOS).")

    detector = None
    if not args.no_detect:
        from ml_ids.detector import Detector
        detector = Detector(args.model, threshold=args.threshold,
                            scan_ports=args.scan_ports, scan_window=args.scan_window)

    packets: queue.Queue = queue.Queue()
    table = FlowTable(idle_timeout=args.idle)
    procs = ProcessMap()

    def emit(flow) -> None:
        flow.process = procs.label(flow)
        if detector is None:
            print(flow.summary())
            return
        alert = detector.check(flow)
        scan = detector.check_scan(flow)
        if scan:
            print(scan.line())
        if alert:
            print(alert.line())
        elif args.show_all:
            print(f"ok {detector.last_probability:4.0%}  " + flow.summary())

    sniffer = start_capture(packets, iface=args.iface)
    mode = f"detecting, threshold {args.threshold:.0%}" if detector else "flows only"
    print(f"Capturing ({mode})... Ctrl+C to stop.")
    try:
        while True:
            try:
                pkt = packets.get(timeout=1.0)
                finished = table.add(pkt)
                if finished:
                    emit(finished)
            except queue.Empty:
                if not sniffer.running:
                    hint = " (is Npcap installed?)" if sys.platform == "win32" else ""
                    sys.exit(f"Capture stopped: {sniffer.exception or 'unknown error'}{hint}")
            for flow in table.expire(time.time()):
                emit(flow)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            sniffer.stop()
        except Exception:
            pass  # already stopped, or capture failed (reported above)
        remaining = table.flush()
        if remaining:
            print(f"\nScoring {len(remaining)} open flows... (Ctrl+C again to skip)")
            try:
                for flow in remaining:
                    emit(flow)
            except KeyboardInterrupt:
                print("Skipped.")
        if detector:
            print("\n" + detector.summary())
            print(f"Alerts saved to {detector.log_path}")


if __name__ == "__main__":
    main()
