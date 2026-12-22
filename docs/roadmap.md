# Plan: an AI driver that finishes top 3 in a 150cc Grand Prix

Mario on the Mach Bike, Mushroom Cup first, then other cups. The real Wii (phone camera) is the final
test. Training happens in Dolphin on this PC; Wii time is 1-3 hours a week.

## Where we are (2026-12-02)
- Dolphin bridge, RL environment and PPO trainer work: about 125 decisions/s with 3 Dolphins.
- Luigi Circuit Time Trial: RL driver 95.9 s (BC driver 121 s), clean lines, but few mini-turbos.
- Drift fix in progress: hold drift at least 50 decisions, mini-turbo reward 6, a penalty for drifts
  let go uncharged, and a bonus for tight (inward) drifting, which pushes wide turn entry.

## Phase 1: finish drifting on Luigi (1 overnight run)
- Run `luigi_drift_2` with the new drift rewards, starting from `luigi_drift_1/actor_latest.pt`.
- Pass when: at least 4 mini-turbos per lap, wasted drifts under 30% of drifts, race time at or under 96 s.
- If it still avoids drifting: raise `--tight-drift`, or add a racing-line reward from the kart position
  in RAM (a best-lap reference line), which tells it directly where a wide entry is.

## Phase 2: all four Mushroom Cup tracks, Time Trial (2-3 overnight runs)
1. Save states at the countdown for Moo Moo Meadows, Mushroom Gorge and Toad's Factory (same menu path
   as Luigi). Track ids 0-3 match tracks.toml.
2. Trainer change: each Dolphin gets its own track (`--state` per env with matching `--track-id`), and
   the log reports race time and mini-turbos per track. Use 4 Dolphins if the PC keeps up, else rotate
   tracks at each reset.
3. Start from the Phase 1 driver; the KL anchor stays the BC driver, which knows all four tracks.
4. Track checks: Mushroom Gorge's gaps (respawns), Toad's Factory's conveyors and walls, Moo Moo's Mega
   Moo areas (off-road share).
- Pass when every track finishes 3/3 races clean, each faster than the BC driver by at least 5%.

## Phase 3: racing in a field, Grand Prix in Dolphin (3-5 overnight runs)
What changes from Time Trial: 11 CPU racers, bumping, items hitting you, the rolling start, and
places that matter.
1. **Unlocks**: check the Dolphin save for 150cc Mushroom Cup. If it's locked, either win 100cc
   Mushroom Cup in Dolphin (the AI or the user can do it) or copy the user's real Wii save into Dolphin
   (Data Management export to SD, then import into Dolphin's NAND).
2. **Save states**: the countdown of each GP race at 150cc. Also VS mode at 150cc with the same 4
   courses: VS allows restarting any single race, which is easier to save at.
3. **New RAM reads**: place per player (already have +0x20), items held and item roulette, getting hit
   (kart_state damage flags), and the CPU racers' completion for a "distance to the pack" signal.
4. **Reward changes**:
   - Keep progress; add place: a small bonus per decision for each place above 4th, a larger bonus
     at finish (1st +30, 2nd +20, 3rd +10, 4th-6th 0, worse negative).
   - A penalty for losing places in a short window (being passed) and a bonus for overtakes.
   - Getting hit stays unpenalised beyond the lost progress (it's mostly luck).
5. **Items**: start with the existing smart-item rules (items.py) running beside the RL driver, with
   the item button outside the RL action. Only later consider letting RL learn items, using the HUD
   recognizer's item label as an input.
6. **Starts**: the boost start (gas at the right moment in the countdown) as a fixed script, since
   the Time Trial env skips the countdown. Measure the timing in Dolphin, then check it on the Wii.
7. **Mid-race pool**: keep saving snapshots in traffic and after getting hit, so the AI practises
   recovering in a crowd (pool_start_prob 0.3-0.5).
8. **Curriculum**: begin at 50cc/100cc GP if 150cc is too hard at first, then move to 150cc.
- Pass when: Mushroom Cup 150cc GP in Dolphin finishes top 3 overall in 4 of 5 cups, and no race
  below 6th.

## Phase 4: transfer to the real Wii (1-3 hours a week)
1. **Camera test without the Wii**: Dolphin fullscreen on the TV, filmed by the phone, driven by the
   normal live worker. This checks the camera path (lag, colour, framing) with no Wii time used.
2. **Live settings**: ControlFilter `drift_min_hold_s` = hold decisions / 30 (50 -> 1.67 s); steady gas
   on; the same steering tilt (45°).
3. **Wii sessions**: one Time Trial per track first, then a 150cc Mushroom Cup GP. Record the video and
   the results.
4. **Close the gap**: if it struggles on the Wii, use the recorded camera frames to fine-tune the
   picture side only (a short BC pass with the RL driver's own actions), or raise the episode-look
   strength in training.
- Pick models by Wii results, not Dolphin scores.

## Phase 5: other cups
Repeat Phases 2-4 per cup (Flower, Star, Special), training on all unlocked tracks together so older
tracks aren't forgotten. Each new cup needs save states and track ids; tracks.toml has the list.

## Risks and how to see them early
- **Forgetting older tracks**: always evaluate every trained track every 100 updates.
- **Dolphin vs Wii differences** (camera lag, picture): train with 2-decision delay and episode looks;
  test on the TV-in-Dolphin setup before spending Wii time.
- **CPU races are random**: compare models over 5+ races, not one.
- **Disk**: each run's mid-race pool is about 2.5 GB; delete old pools after a run.
