"""PC <-> ESP32 serial framing (docs/design.md §3).

Frame: A5 5A | type u8 | len u8 | payload[len] | crc16 (LE)
CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over type, len and payload.
All multi-byte fields are little-endian.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import serial
from serial.tools import list_ports

SYNC = b"\xA5\x5A"
USB_SERIAL_VIDS = {0x1A86, 0x10C4, 0x0403}  # WCH (CH34x/CH910x), Silicon Labs, FTDI

# PC -> ESP
T_STATE = 0x01
T_SYNC = 0x02
T_RECONNECT = 0x03
T_DISCONNECT = 0x04
T_EXT = 0x05  # reserved: extension bytes (Classic Controller, later)

# ESP -> PC
T_TELEMETRY = 0x80
T_LOG = 0x81
T_HCI_DUMP = 0x82

MAX_PAYLOAD = 255


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def encode(ftype: int, payload: bytes = b"") -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload too long")
    body = bytes((ftype, len(payload))) + payload
    return SYNC + body + struct.pack("<H", crc16_ccitt(body))


def encode_state(seq: int, buttons: int, ax: int, ay: int, az: int, flags: int = 0) -> bytes:
    payload = struct.pack("<BHHHHB", seq & 0xFF, buttons & 0xFFFF, ax, ay, az, flags)
    return encode(T_STATE, payload)


@dataclass
class Frame:
    type: int
    payload: bytes


class Decoder:
    """Incremental decoder. Unframed bytes (boot ROM output) are skipped."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._text = bytearray()
        self.bad_crc = 0
        self.skipped = 0

    def take_lines(self) -> list[str]:
        """Complete lines of plain text the firmware printed between frames."""
        *lines, rest = self._text.split(b"\n")
        self._text = bytearray(rest[-400:])
        return [l.decode("ascii", "replace").strip() for l in lines if l.strip()]

    def feed(self, data: bytes) -> list[Frame]:
        self._buf += data
        out: list[Frame] = []
        while True:
            i = self._buf.find(SYNC)
            if i < 0:
                keep = 1 if self._buf.endswith(SYNC[:1]) else 0
                self.skipped += len(self._buf) - keep
                self._text += self._buf[: len(self._buf) - keep]
                del self._buf[: len(self._buf) - keep]
                return out
            if i:
                self.skipped += i
                self._text += self._buf[:i]
                del self._buf[:i]
            if len(self._buf) < 4:
                return out
            n = self._buf[3]
            total = 2 + 2 + n + 2
            if len(self._buf) < total:
                return out
            body = bytes(self._buf[2 : 4 + n])
            (crc,) = struct.unpack_from("<H", self._buf, 4 + n)
            if crc == crc16_ccitt(body):
                out.append(Frame(body[0], body[2:]))
                del self._buf[:total]
            else:
                self.bad_crc += 1
                del self._buf[:1]  # resync on the next A5 5A


@dataclass
class Telemetry:
    hid: bool = False
    continuous: bool = False
    rumble: bool = False
    ir: bool = False
    speaker: bool = False
    link: bool = False
    discoverable: bool = False
    leds: int = 0
    mode: int = 0
    last_seq: int = 0
    reports_per_s: int = 0
    states_per_s: int = 0
    bad_frames: int = 0
    wii_addr: str = ""

    @classmethod
    def parse(cls, payload: bytes) -> "Telemetry | None":
        if len(payload) != 16:
            return None
        flags, leds, mode, seq, reports, states, bad, addr = struct.unpack("<BBBBHHH6s", payload)
        return cls(
            hid=bool(flags & 0x01), continuous=bool(flags & 0x02), rumble=bool(flags & 0x04),
            ir=bool(flags & 0x08), speaker=bool(flags & 0x10), link=bool(flags & 0x20),
            discoverable=bool(flags & 0x40), leds=leds, mode=mode, last_seq=seq,
            reports_per_s=reports, states_per_s=states, bad_frames=bad,
            wii_addr=":".join(f"{b:02X}" for b in addr),
        )


def find_port() -> str:
    """Pick the one USB-serial adapter attached, or explain why that isn't possible."""
    ports = [p for p in list_ports.comports() if p.vid in USB_SERIAL_VIDS]
    if len(ports) == 1:
        return ports[0].device
    names = ", ".join(p.device for p in ports) or "none found"
    raise RuntimeError(f"Could not pick the ESP32 port ({names}). Use --port COMx.")


class SerialLink:
    def __init__(self, port: str, baud: int = 921600) -> None:
        self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0, write_timeout=0.02,
                                         do_not_open=True)
        # Keep DTR/RTS low: on a devkit they drive reset and BOOT.
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()
        self.decoder = Decoder()
        self.seq = 0
        self.dropped_writes = 0

    def _write(self, data: bytes) -> None:
        try:
            self.ser.write(data)
        except serial.SerialTimeoutException:
            self.dropped_writes += 1

    def send_state(self, buttons: int, ax: int, ay: int, az: int) -> int:
        seq = self.seq
        self.seq = (seq + 1) & 0xFF
        self._write(encode_state(seq, buttons, ax, ay, az))
        return seq

    def send_command(self, ftype: int) -> None:
        self._write(encode(ftype))

    def poll(self) -> list[Frame]:
        waiting = self.ser.in_waiting
        return self.decoder.feed(self.ser.read(waiting)) if waiting else []

    def close(self) -> None:
        self.ser.close()
