"""Find, label and check the POW sign above the kart.

    .venv-ml\\Scripts\\python tools\\find_pow.py extract          # events + crops + timeline strips
    .venv-ml\\Scripts\\python tools\\find_pow.py apply MARKS.json  # timeline marks -> hand labels
    .venv-ml\\Scripts\\python tools\\find_pow.py scan             # look for POWs not yet labeled
    .venv-ml\\Scripts\\python tools\\find_pow.py check            # event-level results on held-out races

Events are your hand dodges (3+ quick Q presses), the times you fired a POW yourself (its sign shows too),
and POWs confirmed from a scan. MARKS.json maps an event id to [first, last] strip tiles where the sign
shows, or [] when it never shows.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import sys

import cv2
import numpy as np

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))
sys.path.insert(0, str(HOST_DIR / "tools"))

from train_hud import ROOT, session_of  # noqa: E402
from wiikart.ml.dataset import find_sessions, read_frame_times  # noqa: E402
from wiikart.ml.hud import crop  # noqa: E402

CROPS = ROOT / "pow"
STRIPS = ROOT / "pow_strips"
EVENTS = ROOT / "pow_events.json"
CANDIDATES = ROOT / "pow_candidates.json"
SPARSE = 20             # one negative frame in this many
BEFORE_S, AFTER_S = 3.0, 1.0
STRIP_STEP = 2          # every 2nd frame on a strip
EDGE = 2                # frames next to the first/last visible tile are left unlabeled (fading)
BURST_GAP_S, BURST_MIN = 0.6, 3


def tag(session: pathlib.Path) -> str:
    return f"{session.parent.name}__{session.name}"


def q_bursts(session: pathlib.Path) -> list[int]:
    """Times (ns) where a human pressed trick 3+ times in quick succession."""
    with (session / "controls.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    edges, was = [], False
    for r in rows:
        on = r["trick"] == "1" and r["driver"] == "human"
        if on and not was:
            edges.append(int(r["t_ns"]))
        was = on
    out, i = [], 0
    while i < len(edges):
        j = i
        while j + 1 < len(edges) and edges[j + 1] - edges[j] < BURST_GAP_S * 1e9:
            j += 1
        if j - i + 1 >= BURST_MIN:
            out.append(edges[i])
        i = j + 1
    return out


def own_pows() -> dict[str, int]:
    """Session tag -> last frame where our item slot showed a POW (it was fired right after)."""
    path = ROOT / "hand_labels.json"
    if not path.exists():
        return {}
    last: dict[str, int] = {}
    for name, cls in json.loads(path.read_text(encoding="utf-8")).get("item", {}).items():
        if cls == "pow":
            s, frame = name.rsplit("__", 1)
            last[s] = max(last.get(s, 0), int(frame[:-4]))
    return last


def load_events() -> list[dict]:
    return json.loads(EVENTS.read_text(encoding="utf-8")) if EVENTS.exists() else []


def save_json(path: pathlib.Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def find_events(sessions: list[pathlib.Path]) -> list[dict]:
    events = [e for e in load_events() if e["kind"] == "found"]     # keep scan finds
    own = own_pows()
    for s in sessions:
        times = read_frame_times(s / "frames.csv")
        fps = (len(times) - 1) / max((times[-1] - times[0]) / 1e9, 1e-6)
        for t in q_bursts(s):
            k = int(np.searchsorted(times, t))
            events.append({"session": tag(s), "kind": "dodge", "first": max(0, k - round(BEFORE_S * fps)),
                           "last": min(len(times) - 1, k + round(AFTER_S * fps))})
        if tag(s) in own:
            k = own[tag(s)]
            events.append({"session": tag(s), "kind": "own", "first": max(0, k - 30),
                           "last": min(len(times) - 1, k + 150)})
    seen, unique = set(), []
    for e in sorted(events, key=lambda e: (e["session"], e["first"])):
        key = (e["session"], e["first"] // 30)
        if key not in seen:
            seen.add(key)
            unique.append(e)
    for i, e in enumerate(unique):
        e["id"] = i
    return unique


def strip_frames(e: dict) -> list[int]:
    return list(range(e["first"], e["last"] + 1, STRIP_STEP))


def extract(data: pathlib.Path) -> int:
    sessions = find_sessions(data)
    events = find_events(sessions)
    save_json(EVENTS, events)
    by_session = collections.defaultdict(list)
    for e in events:
        by_session[e["session"]].append(e)
    CROPS.mkdir(parents=True, exist_ok=True)
    STRIPS.mkdir(parents=True, exist_ok=True)
    for old in STRIPS.glob("event_*.jpg"):      # event numbers change when events are added
        old.unlink()
    for n, s in enumerate(sessions, 1):
        dense = {f for e in by_session[tag(s)] for f in range(e["first"], e["last"] + 1)}
        cap, index, kept = cv2.VideoCapture(str(s / "video.avi")), 0, {}
        while cap.grab():
            if index % SPARSE == 0 or index in dense:
                ok, image = cap.retrieve()
                if ok:
                    part = crop(image, "pow")
                    cv2.imwrite(str(CROPS / f"{tag(s)}__{index:06d}.jpg"), part, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if index in dense:
                        kept[index] = part
            index += 1
        cap.release()
        for e in by_session[tag(s)]:
            tiles = []
            for k, f in enumerate(strip_frames(e)):
                if f not in kept:
                    continue
                t = cv2.copyMakeBorder(cv2.resize(kept[f], (160, 80)), 12, 0, 0, 1, cv2.BORDER_CONSTANT)
                cv2.putText(t, str(k), (2, 10), 0, 0.34, (0, 255, 255), 1)
                tiles.append(t)
            while len(tiles) % 10:
                tiles.append(np.zeros_like(tiles[0]))
            sheet = np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)])
            cv2.imwrite(str(STRIPS / f"event_{e['id']:03d}_{e['kind']}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{n}/{len(sessions)} {s.name}", flush=True)
    print(f"{len(events)} events: {dict(collections.Counter(e['kind'] for e in events))}")
    return 0


def apply(marks_path: pathlib.Path) -> int:
    events = {e["id"]: e for e in load_events()}
    marks = {int(k): v for k, v in json.loads(marks_path.read_text(encoding="utf-8")).items()}
    missing = sorted(set(events) - set(marks))
    if missing:
        print(f"No marks for events {missing}", file=sys.stderr)
        return 1
    labels: dict[str, str] = {}
    windows = collections.defaultdict(list)
    for i, e in events.items():
        frames = strip_frames(e)
        windows[e["session"]].append((e["first"], e["last"]))
        shown = marks[i]
        lo, hi = (frames[shown[0]], frames[shown[1]]) if shown else (None, None)
        for f in range(e["first"], e["last"] + 1):
            name = f"{e['session']}__{f:06d}.jpg"
            if not (CROPS / name).exists():
                continue
            if lo is not None and lo + EDGE <= f <= hi - EDGE:
                labels[name] = "pow"
            elif lo is None or f < lo - EDGE - STRIP_STEP or f > hi + EDGE + STRIP_STEP:
                labels[name] = "none"
    for path in CROPS.glob("*.jpg"):
        s, frame = path.name.rsplit("__", 1)
        f = int(frame[:-4])
        if f % SPARSE == 0 and not any(a <= f <= b for a, b in windows[s]):
            labels.setdefault(path.name, "none")
    hand_path = ROOT / "hand_labels.json"
    hand = json.loads(hand_path.read_text(encoding="utf-8")) if hand_path.exists() else {}
    hand["pow"] = labels
    save_json(hand_path, hand)
    print(f"{len(labels)} labels: {dict(collections.Counter(labels.values()))}")
    return 0


def pow_probs(model_path: pathlib.Path, session: pathlib.Path, step: int):
    import torch

    from wiikart.ml.hud import network_crop
    from wiikart.ml.hud_model import load_hud

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_hud(model_path, device)
    if "pow" not in model.trained:
        raise ValueError(f"{model_path.name} has no POW reading yet")
    cap, index, frames, batch, out = cv2.VideoCapture(str(session / "video.avi")), 0, [], [], []

    def flush() -> None:
        if batch:
            x = torch.from_numpy(np.stack(batch).transpose(0, 3, 1, 2).copy()).to(device).float() / 255
            with torch.inference_mode():
                out.extend(torch.softmax(model(x, "pow"), 1)[:, 1].cpu().numpy().tolist())
            batch.clear()

    while cap.grab():
        if index % step == 0:
            ok, image = cap.retrieve()
            if ok:
                frames.append(index)
                batch.append(network_crop(image, "pow"))
                if len(batch) == 256:
                    flush()
        index += 1
    cap.release()
    flush()
    return np.array(frames), np.array(out)


def scan(data: pathlib.Path, model_path: pathlib.Path) -> int:
    windows = collections.defaultdict(list)
    for e in load_events():
        windows[e["session"]].append((e["first"], e["last"]))
    found = []
    for s in find_sessions(data):
        frames, probs = pow_probs(model_path, s, 3)
        hits = [int(f) for f, p in zip(frames, probs)
                if p >= 0.5 and not any(a <= f <= b for a, b in windows[tag(s)])]
        group: list[int] = []
        for f in hits + [10 ** 9]:
            if group and f - group[-1] > 30:
                found.append({"session": tag(s), "frame": group[len(group) // 2], "frames": len(group),
                              "peak": float(probs[np.searchsorted(frames, group)].max())})
                group = []
            group.append(f)
        print(f"{s.name}: {sum(1 for c in found if c['session'] == tag(s))} candidates", flush=True)
    for i, c in enumerate(found):
        c["id"] = i
    save_json(CANDIDATES, found)
    tiles = []
    for c in found[:60]:
        track, name = c["session"].split("__")
        cap = cv2.VideoCapture(str(data / track / name / "video.avi"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, c["frame"])
        ok, image = cap.read()
        cap.release()
        if not ok:
            continue
        t = cv2.copyMakeBorder(cv2.resize(crop(image, "pow"), (200, 100)), 14, 0, 0, 1, cv2.BORDER_CONSTANT)
        cv2.putText(t, f"{c['id']} p{c['peak']:.2f} n{c['frames']}", (2, 11), 0, 0.36, (0, 255, 255), 1)
        tiles.append(t)
    if tiles:
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(ROOT / "pow_candidates.jpg"), np.vstack([np.hstack(tiles[i:i + 6])
                                                                 for i in range(0, len(tiles), 6)]))
    print(f"{len(found)} candidates outside known events -> {CANDIDATES.name}, pow_candidates.jpg")
    return 0


def promote(ids: list[int], data: pathlib.Path) -> int:
    """Confirmed scan candidates become events. Run extract again afterwards."""
    candidates = {c["id"]: c for c in json.loads(CANDIDATES.read_text(encoding="utf-8"))}
    events = load_events()
    for i in ids:
        c = candidates[i]
        track, name = c["session"].split("__")
        count = len(read_frame_times(data / track / name / "frames.csv"))
        events.append({"session": c["session"], "kind": "found", "first": max(0, c["frame"] - 75),
                       "last": min(count - 1, c["frame"] + 60), "id": -1})
    save_json(EVENTS, events)
    print(f"Added {len(ids)} events. Run extract again, then mark the new strips.")
    return 0


def check(data: pathlib.Path, model_path: pathlib.Path, rules_need: int | None = None,
          rules_frames: int | None = None) -> int:
    """Each held-out race replayed frame by frame through the same vote the AI uses."""
    from wiikart.ml.items import ItemRules

    rules_need = rules_need or ItemRules().pow_vote_need
    rules_frames = rules_frames or ItemRules().pow_vote_frames
    hand = json.loads((ROOT / "hand_labels.json").read_text(encoding="utf-8")).get("pow", {})
    sessions = sorted({session_of(n) for n in hand})
    held = set(sessions[::5])
    events = [e for e in load_events() if e["session"] in held]
    conf = ItemRules().min_confidence
    print(f"{len(held)} held-out races, {len(events)} labeled events in them")
    false_alarms = 0
    for s in find_sessions(data):
        if tag(s) not in held:
            continue
        frames, probs = pow_probs(model_path, s, 1)
        recent: collections.deque = collections.deque(maxlen=rules_frames)
        stable = []
        for p in probs:
            recent.append(p >= conf)
            stable.append(sum(recent) >= rules_need)
        stable = np.array(stable)
        mine = [e for e in events if e["session"] == tag(s)]
        shown = {n for n, c in hand.items() if c == "pow" and session_of(n) == tag(s)}
        for e in mine:
            visible = sorted(int(n.rsplit("__", 1)[1][:-4]) for n in shown if e["first"] <= int(n.rsplit("__", 1)[1][:-4]) <= e["last"])
            hits = [f for f in range(e["first"], e["last"] + 1) if stable[f]]
            if not visible:
                print(f"  {e['kind']} event in {s.name}: no sign labeled; {len(hits)} stable POW frames")
                continue
            delay = (hits[0] - visible[0]) / 30 if hits else None
            print(f"  {e['kind']} event in {s.name}: " + ("MISSED" if delay is None else f"seen {delay:+.2f} s after the first labeled frame"))
        outside = np.ones(len(stable), dtype=bool)
        for e in mine:
            outside[e["first"]:e["last"] + 1] = False
        edges = np.flatnonzero(stable & outside & ~np.r_[False, (stable & outside)[:-1]])
        false_alarms += len(edges)
        if len(edges):
            print(f"  {s.name}: false POW at frames {edges.tolist()[:10]}")
    print(f"False POW sightings in held-out races: {false_alarms}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("extract", "apply", "scan", "promote", "check"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--data", type=pathlib.Path, default=HOST_DIR / "data")
    ap.add_argument("--model", type=pathlib.Path, default=HOST_DIR / "models" / "hud.pt")
    a = ap.parse_args()
    if a.step == "extract":
        return extract(a.data)
    if a.step == "apply":
        return apply(pathlib.Path(a.args[0]))
    if a.step == "scan":
        return scan(a.data, a.model)
    if a.step == "promote":
        return promote([int(x) for x in a.args], a.data)
    return check(a.data, a.model)


if __name__ == "__main__":
    sys.exit(main())
