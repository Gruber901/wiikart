#!/usr/bin/env python3
"""Trace a racer's path from a gameplay video and write an autopilot timeline.

The video must show the minimap with the racer's icon. Give the minimap region
and a box around the icon on one clear frame; the icon is then followed through
the whole race. Example (Rainbow Road video, 640x360):

    python tools/extract_timeline.py race.mp4 --track rainbow_road --start 26.1 \\
        --roi 405,125,175,195 --template-time 100 --template-box 536,163,22,27

Writes host/timelines/<track>.json plus <track>.preview.png (path coloured by
steering) and <track>.template.png, so the result can be checked by eye.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import cv2

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))

from wiikart import tracing  # noqa: E402


def box(text: str) -> tuple[int, int, int, int]:
    try:
        x, y, w, h = (int(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected four integers: x,y,width,height") from None
    return x, y, w, h


def times(text: str) -> list[float]:
    try:
        return [float(v) for v in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("expected seconds separated by commas") from None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("video", type=pathlib.Path)
    ap.add_argument("--track", required=True, help="name used for the output files")
    ap.add_argument("--start", type=float, required=True, help="video time (s) when the race clock starts")
    ap.add_argument("--end", type=float, help="video time (s) to stop (default: end of video)")
    ap.add_argument("--roi", type=box, required=True, help="minimap region x,y,w,h in frame pixels")
    ap.add_argument("--template-time", type=float, required=True, help="video time (s) with a clear icon")
    ap.add_argument("--template-box", type=box, required=True, help="box around the icon x,y,w,h")
    ap.add_argument("--out", type=pathlib.Path, help="timeline file (default: timelines/<track>.json)")
    ap.add_argument("--stride", type=int, default=3, help="frames between samples (default 3)")
    ap.add_argument("--local-score", type=float, default=0.60,
                    help="minimum match quality near the last position (default 0.60)")
    ap.add_argument("--global-score", type=float, default=0.75,
                    help="minimum match quality when searching the whole minimap (default 0.75)")
    ap.add_argument("--search", type=int, default=6,
                    help="pixels the icon may move between samples (default 6)")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--lap-times", type=times, help="lap-line times in seconds since the start, if the automatic ones are wrong")
    ap.add_argument("--peak", type=float, default=0.8, help="steering for the hardest turns (default 0.8)")
    ap.add_argument("--gain", type=float, help="steering per rad/s, instead of --peak")
    ap.add_argument("--lead", type=float, default=0.25, help="steer this many seconds earlier (default 0.25)")
    ap.add_argument("--no-drift", action="store_true", help="don't add drift events for long hard turns")
    ap.add_argument("--force", action="store_true", help="overwrite a timeline that has learned nudges")
    args = ap.parse_args()

    out = args.out or HOST_DIR / "timelines" / f"{args.track}.json"
    if out.exists() and not args.force:
        try:
            learned = sum(1 for v in json.loads(out.read_text(encoding="utf-8")).get("adjust", [])
                          if abs(v) >= 0.02)
        except (OSError, ValueError, TypeError):
            learned = 0
        if learned:
            print(f"{out} has {learned} spots of learned nudges that would be lost. "
                  "Use --force to overwrite.", file=sys.stderr)
            return 1

    try:
        fps, duration, width, height = tracing.video_info(args.video)
        print(f"Video: {width}x{height}, {fps:.2f} fps, {duration:.0f} s")
        template = tracing.cut_template(args.video, args.template_time, args.template_box)
        trace = tracing.TraceConfig(args.roi, stride=args.stride, local_min_score=args.local_score,
                                    global_min_score=args.global_score, search_radius_px=args.search)
        build = tracing.BuildConfig(track=args.track, laps=args.laps, lap_times=args.lap_times,
                                    peak_steer=args.peak, gain=args.gain, lead_s=args.lead,
                                    drift=not args.no_drift)
        print("Tracing the icon (this can take a minute)...")
        result = tracing.trace_video(args.video, template, trace, build, args.start, args.end)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    result.timeline.save(out)
    cv2.imwrite(str(out.with_suffix(".preview.png")), tracing.render_preview(result, args.roi))
    cv2.imwrite(str(out.with_suffix(".template.png")), cv2.resize(template, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST))
    print(tracing.describe(result.report))
    print(f"drift events: {len(result.timeline.events)}")
    print(f"Wrote {out}")
    print(f"Check {out.with_suffix('.preview.png').name}: the path should follow the track outline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
