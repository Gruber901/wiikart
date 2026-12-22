from collections import deque

from tools import dump_eeprom as d


class FakeRemote:
    """Answers 0x17 reads with 0x21 chunks, optionally with noise and a lost reply."""

    def __init__(self, image, lose_first=False):
        self.image = image
        self.rx = deque()
        self.lose_first = lose_first

    def write(self, pkt):
        assert pkt[0] == 0x17 and pkt[1] & 0x04 == 0  # EEPROM space only
        addr, size = (pkt[3] << 8) | pkt[4], (pkt[5] << 8) | pkt[6]
        if self.lose_first:
            self.lose_first = False
            return
        self.rx.append(bytes((0x30, 0, 0)))  # unrelated input report
        for off in range(0, size, 16):
            n = min(16, size - off)
            a = addr + off
            chunk = self.image[a:a + n].ljust(16, b"\0")
            self.rx.append(bytes((0x21, 0, 0, (n - 1) << 4, a >> 8, a & 0xFF)) + chunk)

    def read(self, timeout):
        if self.rx:
            return self.rx.popleft()
        raise TimeoutError("no reply")


def make_image():
    image = bytearray(i & 0xFF for i in range(d.EEPROM_SIZE))
    cal = bytes((0x80, 0x80, 0x80, 0, 0x9A, 0x9A, 0x9A, 0, 0, 0xA3))
    image[0x16:0x20] = cal
    image[0x20:0x2A] = cal
    return bytes(image)


def test_full_dump_matches():
    image = make_image()
    got = d.dump(FakeRemote(image))
    assert got == image
    assert d.calibration_ok(got) == [True, True]


def test_retries_after_lost_reply():
    image = make_image()
    assert d.dump(FakeRemote(image, lose_first=True)) == image


def test_bad_checksum_detected():
    image = bytearray(make_image())
    image[0x16] ^= 0xFF
    assert d.calibration_ok(bytes(image)) == [False, True]
