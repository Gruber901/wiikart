#!/usr/bin/env python3
"""Dump a real Wii Remote's EEPROM (0x0000-0x16FF) through Linux hidraw.

Standard library only, so it runs on a Linux live USB as is:

    sudo python3 dump_eeprom.py -o wiimote_ref

Writes <out>/eeprom.bin and <out>/address.txt. The remote must already be
connected over Bluetooth. Reads only: it never writes to the remote's memory.
"""
from __future__ import annotations

import argparse
import glob
import os
import select
import sys
import time

EEPROM_SIZE = 0x1700
BLOCK_SIZE = 0x100
CALIB_ADDRS = (0x0016, 0x0020)
WIIMOTE_PRODUCTS = ("00000306", "00000330")  # RVL-CNT-01, RVL-CNT-01-TR


class ReadError(Exception):
    pass


class HidrawDevice:
    def __init__(self, path: str) -> None:
        self.fd = os.open(path, os.O_RDWR)

    def write(self, data: bytes) -> None:
        os.write(self.fd, data)

    def read(self, timeout: float) -> bytes | None:
        ready, _, _ = select.select([self.fd], [], [], timeout)
        return os.read(self.fd, 64) if ready else None

    def close(self) -> None:
        os.close(self.fd)


def find_wiimotes() -> list[tuple[str, str]]:
    """Return (/dev/hidrawN, bluetooth address) for each connected remote."""
    found = []
    for node in sorted(glob.glob("/sys/class/hidraw/hidraw*")):
        try:
            with open(os.path.join(node, "device", "uevent"), encoding="utf-8") as f:
                info = dict(l.strip().split("=", 1) for l in f if "=" in l)
        except OSError:
            continue
        parts = info.get("HID_ID", "").split(":")
        if len(parts) == 3 and parts[1].upper().endswith("057E") and parts[2] in WIIMOTE_PRODUCTS:
            found.append(("/dev/" + os.path.basename(node), info.get("HID_UNIQ", "unknown")))
    return found


def read_block(dev, addr: int, size: int, timeout: float = 1.0) -> bytes:
    """Request size bytes at addr and reassemble the 0x21 replies."""
    dev.write(bytes((0x17, 0x00, 0x00, addr >> 8, addr & 0xFF, size >> 8, size & 0xFF)))
    out = bytearray()
    deadline = time.monotonic() + timeout
    while len(out) < size:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"timeout at 0x{addr + len(out):04X}")
        report = dev.read(left)
        if not report or report[0] != 0x21 or len(report) < 22:
            continue  # other input reports can arrive in between
        err = report[3] & 0x0F
        if err:
            raise ReadError(f"remote returned error {err} at 0x{addr + len(out):04X}")
        if ((report[4] << 8) | report[5]) != addr + len(out):
            continue  # stale reply from an earlier, retried request
        out += report[6:6 + (report[3] >> 4) + 1]
    return bytes(out[:size])


def dump(dev, retries: int = 5, progress=None) -> bytes:
    image = bytearray()
    while len(image) < EEPROM_SIZE:
        addr = len(image)
        size = min(BLOCK_SIZE, EEPROM_SIZE - addr)
        for attempt in range(retries):
            try:
                image += read_block(dev, addr, size)
                break
            except TimeoutError:
                if attempt == retries - 1:
                    raise
        if progress:
            progress(len(image))
    return bytes(image)


def calibration_ok(image: bytes) -> list[bool]:
    return [(sum(image[a:a + 9]) + 0x55) & 0xFF == image[a + 9] for a in CALIB_ADDRS]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default="wiimote_ref", help="output folder")
    ap.add_argument("-d", "--device", help="hidraw path (default: auto-detect)")
    args = ap.parse_args()

    address = "unknown"
    path = args.device
    if not path:
        remotes = find_wiimotes()
        if len(remotes) != 1:
            print(f"Expected 1 connected Wii Remote, found {len(remotes)}.", file=sys.stderr)
            return 1
        path, address = remotes[0]

    print(f"Reading {path} (address {address})")
    dev = HidrawDevice(path)
    try:
        image = dump(dev, progress=lambda n: print(f"\r{n}/{EEPROM_SIZE} bytes", end="", flush=True))
    except (TimeoutError, ReadError) as e:
        print(f"\nDump failed: {e}", file=sys.stderr)
        return 1
    finally:
        dev.close()
    print()

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "eeprom.bin"), "wb") as f:
        f.write(image)
    with open(os.path.join(args.out, "address.txt"), "w", encoding="utf-8") as f:
        f.write(address + "\n")

    checks = calibration_ok(image)
    print(f"Saved to {args.out}/")
    print(f"Accel calibration checksums: 0x0016 {'OK' if checks[0] else 'BAD'}, "
          f"0x0020 {'OK' if checks[1] else 'BAD'}")
    if not any(checks):
        print("Both checksums are bad, so this dump is probably corrupt. Run it again.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
