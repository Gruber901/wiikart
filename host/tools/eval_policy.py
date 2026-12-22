"""Gate report. Reads races recorded while the AI drove and the results you enter for them.

    python tools\\eval_policy.py mark data\\luigi_circuit\\20261121_120000 finished
    python tools\\eval_policy.py report
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]


def summarize(session: pathlib.Path) -> dict | None:
    """AI share and takeovers from controls.csv, plus the entered result."""
    ai = total = takeovers = 0
    with (session / "controls.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            total += 1
            ai += row["driver"] == "ai"
            takeovers += row["takeover"] == "1"
    if not ai:
        return None
    meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
    return {"session": session.name, "track": session.parent.name, "ai_share": ai / total,
            "takeovers": takeovers, "result": meta.get("result"), "notes": meta.get("result_notes", "")}


def clean_streak(races: list[dict]) -> int:
    """Consecutive most recent races finished with no takeover."""
    streak = 0
    for race in reversed(races):
        if race["result"] != "finished" or race["takeovers"]:
            break
        streak += 1
    return streak


def report(data: pathlib.Path) -> int:
    by_track: dict[str, list[dict]] = {}
    for controls in sorted(data.glob("*/*/controls.csv")):
        race = summarize(controls.parent)
        if race:
            by_track.setdefault(race["track"], []).append(race)
    if not by_track:
        print("No AI-driven races recorded yet.")
        return 0
    for track, races in sorted(by_track.items()):
        marked = [r for r in races if r["result"]]
        finished = sum(r["result"] == "finished" for r in marked)
        streak = clean_streak(marked)
        gate = "PASS" if streak >= 3 else "not yet"
        print(f"{track:18s} races {len(races):3d}  finished {finished}/{len(marked)} marked  "
              f"takeovers {sum(r['takeovers'] for r in races):3d}  clean streak {streak}  gate {gate}")
        unmarked = len(races) - len(marked)
        if unmarked:
            print(f"{'':18s} {unmarked} race(s) still need a result (use: mark)")
    return 0


def mark(session: pathlib.Path, result: str, notes: str) -> int:
    path = session / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(result=result, result_notes=notes)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{session.name}: {result}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--data", type=pathlib.Path, default=HOST_DIR / "data")
    m = sub.add_parser("mark")
    m.add_argument("session", type=pathlib.Path)
    m.add_argument("result", choices=["finished", "failed"])
    m.add_argument("--notes", default="")
    args = ap.parse_args()
    return report(args.data) if args.cmd == "report" else mark(args.session, args.result, args.notes)


if __name__ == "__main__":
    sys.exit(main())
