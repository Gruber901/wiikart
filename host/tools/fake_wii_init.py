#!/usr/bin/env python3
"""Replay the Wii's basic init sequence against a connected remote over Linux hidraw.

Checks: status report, calibration read, report mode 0x31 at ~100 Hz, LED set.
Keep this file next to dump_eeprom.py, then run:

    sudo python3 fake_wii_init.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dump_eeprom import HidrawDevice, find_wiimotes, read_block  # noqa: E402

MIN_REPORTS_PER_SEC = 50


def wait_for(dev, report_id: int, timeout: float = 1.0) -> bytes | None:
    deadline = time.monotonic() + timeout
    while (left := deadline - time.monotonic()) > 0:
        report = dev.read(left)
        if report and report[0] == report_id:
            return report
    return None


def request_status(dev) -> bytes | None:
    dev.write(bytes((0x15, 0x00)))
    return wait_for(dev, 0x20)


def count_reports(dev, report_id: int, seconds: float) -> int:
    count = 0
    deadline = time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        report = dev.read(left)
        if report and report[0] == report_id:
            count += 1
    return count


def run_checks(dev, log=print, seconds: float = 1.0) -> bool:
    ok = True

    def check(name: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and passed
        log(f"[{'PASS' if passed else 'FAIL'}] {name}{': ' + detail if detail else ''}")

    status = request_status(dev)
    check("status report", status is not None, status.hex() if status else "no 0x20 reply")

    try:
        cal = read_block(dev, 0x0016, 10)
        valid = (sum(cal[:9]) + 0x55) & 0xFF == cal[9]
        check("calibration read", valid, cal.hex())
    except (TimeoutError, Exception) as e:  # keep going so every check reports
        check("calibration read", False, str(e))

    dev.write(bytes((0x12, 0x04, 0x31)))
    n = count_reports(dev, 0x31, seconds)
    rate = n / seconds
    check("mode 0x31 data reports", rate >= MIN_REPORTS_PER_SEC, f"{rate:.0f} per second")

    dev.write(bytes((0x11, 0x10)))
    status = request_status(dev)
    check("LED set", bool(status) and (status[3] & 0xF0) == 0x10,
          f"flags 0x{status[3]:02X}" if status else "no 0x20 reply")

    dev.write(bytes((0x12, 0x00, 0x30)))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-d", "--device", help="hidraw path (default: auto-detect)")
    args = ap.parse_args()

    path = args.device
    if not path:
        remotes = find_wiimotes()
        if len(remotes) != 1:
            print(f"Expected 1 connected Wii Remote, found {len(remotes)}.", file=sys.stderr)
            return 1
        path, address = remotes[0]
        print(f"Testing {path} (address {address})")

    dev = HidrawDevice(path)
    try:
        passed = run_checks(dev)
    finally:
        dev.close()
    print("All checks passed." if passed else "Some checks FAILED.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
