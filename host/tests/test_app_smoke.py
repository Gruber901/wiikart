import argparse
import collections
import json
import os
import pathlib
import shutil
import threading
import tomllib

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402
import pytest  # noqa: E402

from wiikart.__main__ import HOST_DIR, load_autopilot, run  # noqa: E402
from wiikart.autopilot import NudgeConfig  # noqa: E402

HEADER = "t_monotonic_ns,seq,buttons,ax,ay,az,steer,keys,auto_t,nudge"


def make_config(tmp_path: pathlib.Path) -> pathlib.Path:
    config = (HOST_DIR / "config.toml").read_text(encoding="utf-8")
    eeprom = (HOST_DIR / "../firmware/ref/eeprom.bin").resolve().as_posix()
    config = config.replace('"../firmware/ref/eeprom.bin"', f'"{eeprom}"')
    config = config.replace("timelines/rainbow_road.json", "timelines/test_weave.json")  # small, known file
    path = tmp_path / "config.toml"
    path.write_text(config, encoding="utf-8")
    (tmp_path / "timelines").mkdir()
    shutil.copy(HOST_DIR / "timelines" / "test_weave.json", tmp_path / "timelines")
    return path


def make_args(config: pathlib.Path, **kw) -> argparse.Namespace:
    values = dict(port="loop://", config=config, no_log=False, track="t", character="c", notes="n",
                  seconds=0.25, timeline=None, autostart=False)
    values.update(kw)
    return argparse.Namespace(**values)


def rows(tmp_path: pathlib.Path) -> list[dict]:
    logs = list((tmp_path / "logs").glob("session_*.csv"))
    assert len(logs) == 1
    lines = logs[0].read_text(encoding="utf-8").splitlines()
    header = lines.index(HEADER)
    names = HEADER.split(",")
    return [dict(zip(names, line.split(","))) for line in lines[header + 1:]]


def post_later(delay: float, key: int) -> None:
    threading.Timer(delay, lambda: pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))).start()


def hold_keys(monkeypatch, *keys: int) -> None:
    """Stand in for the keyboard: these keys read as held for the whole run."""
    held = collections.defaultdict(bool, {k: True for k in keys})
    monkeypatch.setattr("wiikart.__main__.get_pressed", lambda: held)


def saved_timeline(tmp_path: pathlib.Path) -> dict:
    return json.loads((tmp_path / "timelines" / "test_weave.json").read_text(encoding="utf-8"))


def test_app_runs_and_logs(tmp_path: pathlib.Path):
    assert run(make_args(make_config(tmp_path))) == 0
    data = rows(tmp_path)
    assert len(data) >= 25                       # about 200 Hz for 0.25 s
    assert all(r["auto_t"] == "" for r in data)  # autopilot never started


def test_autopilot_drives_and_logs_playback_time(tmp_path: pathlib.Path):
    assert run(make_args(make_config(tmp_path), autostart=True)) == 0
    data = rows(tmp_path)
    assert all(r["auto_t"] != "" for r in data)
    assert "accelerate" in data[10]["keys"]
    assert float(data[-1]["auto_t"]) > float(data[0]["auto_t"])


def test_nudging_during_autopilot_is_logged_and_saved(tmp_path: pathlib.Path, monkeypatch):
    hold_keys(monkeypatch, pygame.K_d)                         # hold "steer right" through the run
    assert run(make_args(make_config(tmp_path), autostart=True, seconds=1.0)) == 0
    data = rows(tmp_path)
    assert all(r["auto_t"] != "" for r in data)                # a steering key never stops the autopilot
    assert float(data[-1]["nudge"]) == pytest.approx(0.35, abs=0.01)
    assert float(data[0]["nudge"]) < 0.1                       # it ramps in
    adjust = saved_timeline(tmp_path)["adjust"]
    assert max(adjust) > 0.2 and min(adjust) >= 0              # a right nudge, saved into the file


def test_a_left_nudge_is_saved_as_a_left_correction(tmp_path: pathlib.Path, monkeypatch):
    hold_keys(monkeypatch, pygame.K_a)
    assert run(make_args(make_config(tmp_path), autostart=True, seconds=1.0)) == 0
    adjust = saved_timeline(tmp_path)["adjust"]
    assert min(adjust) < -0.2 and max(adjust) <= 0


@pytest.mark.parametrize("first, second, sign", [(pygame.K_d, pygame.K_a, 1), (pygame.K_a, pygame.K_d, -1)])
def test_the_other_key_mid_nudge_gives_a_gentle_nudge_the_same_way(tmp_path: pathlib.Path, monkeypatch,
                                                                   first, second, sign):
    ticks = iter(range(100_000))

    def first_then_both():                       # hold one key, then add the other from tick 60
        return collections.defaultdict(bool, {first: True, second: next(ticks) >= 60})

    monkeypatch.setattr("wiikart.__main__.get_pressed", first_then_both)
    assert run(make_args(make_config(tmp_path), autostart=True, seconds=1.0)) == 0
    data = rows(tmp_path)
    assert all(r["auto_t"] != "" for r in data)                # steering keys never stop the autopilot
    assert float(data[-1]["nudge"]) == pytest.approx(sign * 0.35 * 0.5, abs=0.01)


def test_no_nudge_means_nothing_is_saved(tmp_path: pathlib.Path, monkeypatch):
    hold_keys(monkeypatch)
    assert run(make_args(make_config(tmp_path), autostart=True, seconds=0.5)) == 0
    assert "adjust" not in saved_timeline(tmp_path)


def test_pressing_a_steering_key_does_not_stop_the_autopilot(tmp_path: pathlib.Path, monkeypatch):
    hold_keys(monkeypatch)
    post_later(0.4, pygame.K_d)                                # delays leave time for pygame to start
    assert run(make_args(make_config(tmp_path), autostart=True, seconds=1.0)) == 0
    assert all(r["auto_t"] != "" for r in rows(tmp_path))


def test_another_driving_key_takes_control_back(tmp_path: pathlib.Path, monkeypatch):
    held = collections.defaultdict(bool)
    ticks = iter(range(10_000))

    def press_w_on_tick_60():                    # counted in ticks, so a slow startup cannot race it
        if next(ticks) == 60:
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_w))
        return held

    monkeypatch.setattr("wiikart.__main__.get_pressed", press_w_on_tick_60)
    assert run(make_args(make_config(tmp_path), autostart=True, seconds=1.2)) == 0
    data = rows(tmp_path)
    assert data[20]["auto_t"] != ""              # playing early on
    assert data[-1]["auto_t"] == ""              # keyboard control after the key press


def test_config_sets_the_nudge_behavior(tmp_path: pathlib.Path):
    config = make_config(tmp_path)
    cfg = {"autopilot": {"timeline": "timelines/test_weave.json", "nudge_max": 0.5, "nudge_lead_s": 0.1}}
    autopilot, _ = load_autopilot(make_args(config), cfg)
    assert autopilot.cfg.max == 0.5 and autopilot.cfg.lead_s == 0.1
    assert autopilot.cfg.ramp_ms == NudgeConfig().ramp_ms      # not in the config: the default
    cfg = {"autopilot": {"timeline": "timelines/test_weave.json"}}
    autopilot, _ = load_autopilot(make_args(config), cfg)
    assert autopilot.cfg == NudgeConfig()


def test_the_shipped_config_loads_the_rainbow_road_timeline():
    config = HOST_DIR / "config.toml"
    cfg = tomllib.loads(config.read_text(encoding="utf-8"))
    autopilot, path = load_autopilot(make_args(config), cfg)
    assert path.name == "rainbow_road.json" and autopilot.timeline.laps
    assert autopilot.cfg.max == cfg["autopilot"]["nudge_max"]


def test_missing_explicit_timeline_is_an_error(tmp_path: pathlib.Path):
    with pytest.raises(ValueError, match="not found"):
        run(make_args(make_config(tmp_path), timeline=tmp_path / "nope.json"))


def test_missing_default_timeline_just_disables_autopilot(tmp_path: pathlib.Path):
    config = make_config(tmp_path)
    (tmp_path / "timelines" / "test_weave.json").unlink()
    assert run(make_args(config, autostart=True)) == 0
    assert all(r["auto_t"] == "" for r in rows(tmp_path))
