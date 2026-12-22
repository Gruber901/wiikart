import math
import struct

from wiikart.sim import mkw_memory
from wiikart.sim.client import Tilt, buttons_for


class FakeMemory:
    def __init__(self):
        self.data = {}

    def put_u32(self, addr, v):
        self.data.update({addr + i: b for i, b in enumerate(struct.pack(">I", v))})

    def put_f32(self, addr, v):
        self.data.update({addr + i: b for i, b in enumerate(struct.pack(">f", v))})

    def _bytes(self, addr, n):
        return bytes(self.data.get(addr + i, 0) for i in range(n))

    def read_u8(self, a):
        return self._bytes(a, 1)[0]

    def read_u16(self, a):
        return struct.unpack(">H", self._bytes(a, 2))[0]

    def read_u32(self, a):
        return struct.unpack(">I", self._bytes(a, 4))[0]

    def read_f32(self, a):
        return struct.unpack(">f", self._bytes(a, 4))[0]


def make_race():
    m = FakeMemory()
    manager, players, rp = 0x80100000, 0x80100100, 0x80100200
    karts, kart_array, kart = 0x80200000, 0x80200100, 0x80200200
    k_state, k_move, k_collide = 0x80300000, 0x80300400, 0x80300800
    m.put_u32(mkw_memory.RACE_MANAGER, manager)
    m.put_u32(manager + 0xC, players)
    m.put_u32(players, rp)
    m.put_u32(manager + 0x28, 2)
    m.put_f32(rp + 0xC, 1.5)
    m.data[rp + 0x20] = 3
    m.put_u32(mkw_memory.KART_OBJECT_MANAGER, karts)
    m.put_u32(karts + 0x20, kart_array)
    m.put_u32(kart_array, kart)
    m.put_u32(kart + 0x1C + 0x4, k_state)
    m.put_u32(kart + 0x1C + 0x28, k_move)
    m.put_u32(kart + 0x1C + 0x30, k_collide)
    m.put_f32(k_move + 0x20, 80.5)
    m.put_f32(k_move + 0xB8, 0.4)
    m.put_f32(k_state + 0x88, -1.0)
    m.put_u32(k_collide + 0x2C, mkw_memory.SURFACE_OFFROAD | mkw_memory.SURFACE_WALL)
    return m


def test_race_state_follows_the_pointer_chain():
    r = mkw_memory.race_state(make_race())
    assert r["race_state"] == "race"
    assert r["completion"] == 1.5 and r["place"] == 3
    assert abs(r["speed"] - 80.5) < 1e-4 and abs(r["surface_speed"] - 0.4) < 1e-6
    assert r["offroad"] and r["wall"] and not r["out_of_bounds"]
    assert r["stick_x"] == -1.0


def test_no_race_when_pointers_are_null():
    assert mkw_memory.race_state(FakeMemory()) is None
    assert mkw_memory.course_info(FakeMemory()) is None


def test_tilt_matches_the_real_wii_settings():
    t = Tilt()
    x, y, z = t.accel(0.0)
    assert math.isclose(x, -9.8) and y == 0.0 and z == 0.0
    x, y, _ = t.accel(1.0)
    assert math.isclose(math.hypot(x, y), 9.8) and y < 0     # steer_sign -1 like config.toml
    assert t.accel(5.0) == t.accel(1.0)                     # clamped


def test_buttons_use_the_sideways_mapping():
    assert buttons_for(["accelerate", "drift", "item"]) == ["Two", "B", "Up"]
    assert buttons_for(["A", "confirm", "accelerate"]) == ["A", "Two"]
