"""Mario Kart Wii (US, RMCE01) race state read from emulator memory.

Standard library only: this module is imported inside Dolphin's embedded Python as well as on the host.
Addresses and offsets come from the TAS community's research (Blounard/mkw-scripts, mkw_classes).
`mem` is anything with read_u8/read_u16/read_u32/read_f32(address), such as dolphin.memory.
"""
from __future__ import annotations

GAME_ID = "RMCE01"

RACE_MANAGER = 0x809B8F70           # -> RaceManager
RACE_CONFIG = 0x809B8F68            # -> RaceConfig
KART_OBJECT_MANAGER = 0x809BD110    # -> KartObjectManager

RACE_STATES = {0: "intro", 1: "countdown", 2: "race", 4: "finished"}

SURFACE_WALL = 0x1
SURFACE_SOLID_OOB = 0x2
SURFACE_OFFROAD = 0x40
SURFACE_BOOST = 0x100
SURFACE_TRICKABLE = 0x800


def valid_pointer(p: int) -> bool:
    return 0x80000000 <= p < 0x81800000 or 0x90000000 <= p < 0x94000000


def read_game_id(mem) -> str:
    return bytes(mem.read_u8(0x80000000 + i) for i in range(6)).decode("ascii", "replace")


def _ptr(mem, address: int) -> int | None:
    p = mem.read_u32(address)
    return p if valid_pointer(p) else None


def course_info(mem) -> dict | None:
    """Course, character and vehicle of player 0, or None outside a race."""
    config = _ptr(mem, RACE_CONFIG)
    if config is None:
        return None
    scenario = config + 0x20
    player0 = scenario + 0x8
    settings = scenario + 0xB48
    return {
        "players": mem.read_u8(scenario + 0x4),
        "course_id": mem.read_u32(settings + 0x0),
        "engine_class": mem.read_u32(settings + 0x4),
        "game_mode": mem.read_u32(settings + 0x8),
        "laps": mem.read_u8(settings + 0x25),
        "vehicle_id": mem.read_u32(player0 + 0x8),
        "character_id": mem.read_u32(player0 + 0xC),
    }


def race_state(mem, player: int = 0) -> dict | None:
    """Everything the reward and the episode logic need, or None when no race is loaded."""
    manager = _ptr(mem, RACE_MANAGER)
    karts = _ptr(mem, KART_OBJECT_MANAGER)
    if manager is None or karts is None:
        return None
    players = _ptr(mem, manager + 0xC)
    kart_array = _ptr(mem, karts + 0x20)
    if players is None or kart_array is None:
        return None
    rp = _ptr(mem, players + 4 * player)
    kart = _ptr(mem, kart_array + 4 * player)
    if rp is None or kart is None:
        return None
    pointers = kart + 0x1C
    k_state = _ptr(mem, pointers + 0x4)
    k_move = _ptr(mem, pointers + 0x28)
    k_collide = _ptr(mem, pointers + 0x30)
    if k_state is None or k_move is None or k_collide is None:
        return None
    surface = mem.read_u32(k_collide + 0x2C)
    return {
        "race_state": RACE_STATES.get(mem.read_u32(manager + 0x28), "other"),
        "race_frame": mem.read_u32(rp + 0x2C),
        "completion": mem.read_f32(rp + 0xC),         # 1.0 at the start line, +1 per lap
        "completion_max": mem.read_f32(rp + 0x10),
        "checkpoint": mem.read_u16(rp + 0xA),
        "place": mem.read_u8(rp + 0x20),
        "respawn": mem.read_u8(rp + 0x21),
        "lap": mem.read_u16(rp + 0x24),
        "speed": mem.read_f32(k_move + 0x20),
        "surface_speed": mem.read_f32(k_move + 0xB8),  # below 1 on off-road
        "drift_state": mem.read_u16(k_move + 0xFC),
        "mt_charge": mem.read_u16(k_move + 0xFE),
        "mt_boost": mem.read_u16(k_move + 0x102),
        "real_turn": mem.read_f32(k_move + 0x158),
        # Bike-only fields (KartMoveBike extends KartMove); meaningless on karts.
        "wheelie_frames": mem.read_u32(k_move + 0x2A8),     # counts up while in a wheelie
        "wheelie_cooldown": mem.read_u16(k_move + 0x2B6),
        "wheelie_rotation": mem.read_f32(k_move + 0x2A0),   # how far the front is lifted
        "stick_x": mem.read_f32(k_state + 0x88),       # the steering the game read from the remote
        "airtime": mem.read_u32(k_state + 0x1C),
        "surface": surface,
        "wall": bool(surface & SURFACE_WALL),
        "offroad": bool(surface & SURFACE_OFFROAD),
        "out_of_bounds": bool(surface & SURFACE_SOLID_OOB),
        "respawn_timer": mem.read_u16(k_collide + 0x48),
    }
