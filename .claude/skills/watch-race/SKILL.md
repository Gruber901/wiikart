---
name: watch-race
description: Run one Mario Kart Wii race in Dolphin at normal game speed with the best current RL driver, so the user can watch it. Use when the user asks to watch, see or show a Dolphin race, or "run a race with the best model".
---

# Watch one Dolphin race

Opens the scripting Dolphin in a window, loads the Luigi Circuit Time Trial countdown state, and lets the
best driver race 3 laps at real speed (30 decisions/s, Dolphin speed limit 100%). Dolphin closes 3 s after
the finish and the script prints the result.

## Best current model

`host/models/rl/luigi_drift_2/best_1600.pt` (93.8 s, about 5 mini-turbos, 0 off-road; drift hold 50,
camera delay 2). When a newer run beats it, update this line and the command below.
If the user names another model or checkpoint, use that path instead.

## Steps

1. Make sure no other scripting Dolphin is using port 47800 (training runs use 47810+, so they don't clash;
   still warn the user that a training run in the background will slow everything down).
2. Run from the repo's `host` folder, in the background (the race takes about
   1.5-2 minutes plus startup):

   ```
   .venv-ml/Scripts/python.exe tools/sim_drive.py --launch --realtime --model models/rl/luigi_drift_2/best_1600.pt --drift-hold 50 --delay 2 --log sim/runs/watch_log.jsonl
   ```

3. Tell the user the Dolphin window is opening so they can watch it.
4. When it finishes, report the `episode 0:` line in plain words: finished or not, time in seconds,
   drifts / mini-turbos, off-road and wall steps. Compare against the 93.8 s reference.

## Options

- `--video sim/runs/watch.mp4` also saves the driver's-eye view (small 320x180).
- Drop `--realtime` (and `--launch`'s speed cap stays) only if the user wants it faster; for uncapped speed
  launch with `tools/sim.py launch` instead and run sim_drive without `--launch`.
- Other start states live in `host/sim/states/`; only `luigi_tt_countdown.sav` is a race start (track id 8 is
  handled by the state; leave `--track-id` at its default as the trained runs did).

## If it goes wrong

- `WinError 4551`: Windows Smart App Control is blocking Dolphin.exe again; the user must turn it off.
- `no Dolphin bridge on port 47800`: Dolphin didn't start the script; check `host/sim/bridge_47800.log`.
- Port already in use: a leftover Dolphin is running; ask before closing it.
