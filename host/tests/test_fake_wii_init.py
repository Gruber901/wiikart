from collections import deque

from tools import fake_wii_init as f


class FakeRemote:
    def __init__(self, stream=True):
        self.rx = deque()
        self.leds = 0
        self.mode = 0x30
        self.stream = stream

    def write(self, pkt):
        if pkt[0] == 0x15:
            self.rx.append(bytes((0x20, 0, 0, self.leds << 4, 0, 0, 0x57)))
        elif pkt[0] == 0x17:
            cal = bytes((0x79, 0x79, 0x7A, 0x10, 0x91, 0x91, 0x92, 0x23, 0x40, 0xE8))
            self.rx.append(bytes((0x21, 0, 0, 0x90, 0x00, 0x16)) + cal.ljust(16, b"\0"))
        elif pkt[0] == 0x12:
            self.mode = pkt[2]
            if self.stream and self.mode == 0x31:
                self.rx.extend(bytes((0x31, 0, 0, 0x79, 0x79, 0x92)) for _ in range(100))
        elif pkt[0] == 0x11:
            self.leds = pkt[1] >> 4

    def read(self, timeout):
        return self.rx.popleft() if self.rx else None


def test_all_checks_pass():
    assert f.run_checks(FakeRemote(), log=lambda _: None, seconds=1.0)


def test_no_data_reports_fails():
    assert not f.run_checks(FakeRemote(stream=False), log=lambda _: None, seconds=0.05)
