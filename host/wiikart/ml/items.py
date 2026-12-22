"""The item rulebook: what the HUD shows + how the road looks -> item button presses. No torch here.

Nothing happens on an uncertain read. A dragged item stays dragged until a rule lets it go.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass

EMPTY, ROULETTE, UNKNOWN = "empty", "roulette", "unknown"
ITEM_CLASSES = (
    EMPTY, ROULETTE, UNKNOWN,
    "banana", "double_banana", "triple_banana",
    "green_shell", "double_green", "triple_green",
    "red_shell", "double_red", "triple_red",
    "mushroom", "double_mushroom", "triple_mushroom", "golden_mushroom",
    "star", "mega_mushroom", "bullet_bill",
    "lightning", "pow", "blooper", "blue_shell", "thunder_cloud",
    "bob_omb", "fake_item_box",
)
QUICK_USE = {"lightning", "pow", "blooper", "blue_shell", "thunder_cloud"}
IMMEDIATE = {"star", "mega_mushroom", "fake_item_box"} | QUICK_USE
STOCK = {       # several of one item: (family, how many)
    "double_banana": ("banana", 2), "triple_banana": ("banana", 3),
    "double_green": ("green", 2), "triple_green": ("green", 3),
    "double_red": ("red", 2), "triple_red": ("red", 3),
    "double_mushroom": ("mushroom", 2), "triple_mushroom": ("mushroom", 3),
}
FAMILY = {"banana": "banana", "green_shell": "green", "red_shell": "red", "mushroom": "mushroom",
          **{name: family for name, (family, _) in STOCK.items()}}

MID_TURN, TURN_ENTRY, STRAIGHT, BEFORE_TURN = "mid_turn", "turn_entry", "straight", "before_turn"
HOP = "hop"             # the drift button was just pressed, or is about to be
BOOST_OPEN = {MID_TURN, STRAIGHT}


@dataclass(frozen=True)
class HudRead:
    item: str | None = None
    item_conf: float = 0.0
    place: int | None = None
    place_conf: float = 0.0
    lap: int | None = None
    lap_conf: float = 0.0
    pow: bool | None = None         # True: a POW sign is above the kart
    pow_conf: float = 0.0


@dataclass
class ItemRules:
    vote_frames: int = 5
    vote_need: int = 4
    min_confidence: float = 0.8
    clear_threshold: float = 0.9        # tune with tools/eval_items.py
    calm_steer: float = 0.15
    turn_steer: float = 0.3             # the same limit the clear-road labels use
    mid_turn_s: float = 0.4
    max_hold_s: float = 20.0
    tap_s: float = 0.12
    aim_s: float = 0.12
    release_s: float = 0.08
    use_cooldown_s: float = 1.0
    golden_repeat_s: float = 0.7
    mushroom_gap_s: float = 3.0         # least time between red mushrooms; golden mushrooms ignore it
    hop_before_prob: float = 0.3        # drift-button probability that counts as "a hop is about to start"
    hop_after_s: float = 1.0            # no mushroom of any kind for this long after a hop begins
    pow_vote_frames: int = 5            # 4 of 5: no false POW in 11 held-out races, all POWs caught
    pow_vote_need: int = 4
    pow_wait_s: float = 1.0             # from the first sight of a POW to the first trick press
    pow_tap_s: float = 0.1              # trick held per press...
    pow_gap_s: float = 0.1              # ...then released: 5 presses a second
    pow_min_spam_s: float = 0.6         # keep pressing at least this long, even if the POW is gone
    pow_max_spam_s: float = 2.0         # never press longer than this
    pow_rearm_s: float = 2.0            # gone this long before another dodge (a fading sign can flicker back)
    pow_self_ignore_s: float = 4.0      # our own POW shows the same sign: ignore it this long


class Vote:
    """A value counts only when most of the last few confident frames agree."""

    def __init__(self, frames: int, need: int, min_confidence: float) -> None:
        self.need, self.min_confidence = need, min_confidence
        self.recent: collections.deque = collections.deque(maxlen=frames)

    def reset(self) -> None:
        self.recent.clear()

    def update(self, value, confidence: float):
        self.recent.append(value if value is not None and confidence >= self.min_confidence else None)
        counts = collections.Counter(v for v in self.recent if v is not None)
        if not counts:
            return None
        best, count = counts.most_common(1)[0]
        return best if count >= self.need else None


class PowDodge:
    """A POW sign above the kart: wait, then shake (trick) repeatedly until it is gone."""

    def __init__(self, rules: ItemRules) -> None:
        self.rules = rules
        self.vote = Vote(rules.pow_vote_frames, rules.pow_vote_need, rules.min_confidence)
        self.reset()

    def reset(self) -> None:
        self.vote.reset()
        self.seen = False
        self._first_at: float | None = None     # first confident frame of the current sighting
        self._start: float | None = None        # when pressing starts (or started)
        self._pressing = False
        self._armed = True
        self._gone_since: float | None = 0.0
        self._ignore_until = -1e9

    def ignore(self, now_s: float) -> None:
        """We just used our own POW."""
        self._ignore_until = now_s + self.rules.pow_self_ignore_s

    def update(self, pow: bool | None, confidence: float, now_s: float) -> tuple[bool, str | None]:
        """Returns (trick held now, event to log)."""
        r = self.rules
        confident = bool(pow) and confidence >= r.min_confidence
        self.seen = self.vote.update(True if confident else None, confidence) is True
        if confident and self._first_at is None:
            self._first_at = now_s
        if not self.seen and not confident:
            self._first_at = None
        if self.seen:
            self._gone_since = None
        elif self._gone_since is None:
            self._gone_since = now_s

        event = None
        if self.seen and now_s < self._ignore_until:
            self._armed = False                 # our own POW: never dodge this one
        if (not self._armed and self._start is None and not self.seen
                and now_s - self._gone_since >= r.pow_rearm_s):
            self._armed = True
        if self.seen and self._armed and self._start is None:
            self._armed = False
            self._start = (self._first_at if self._first_at is not None else now_s) + r.pow_wait_s
            event = "POW seen"
        if self._start is None or now_s < self._start:
            return False, event
        elapsed = now_s - self._start
        if elapsed >= r.pow_max_spam_s or (elapsed >= r.pow_min_spam_s and not self.seen):
            self._start, self._pressing = None, False
            return False, "POW dodge done"
        if not self._pressing:
            self._pressing = True
            event = "POW dodge"
        return elapsed % (r.pow_tap_s + r.pow_gap_s) < r.pow_tap_s, event


class ItemBrain:
    def __init__(self, rules: ItemRules | None = None) -> None:
        self.rules = rules or ItemRules()
        r = self.rules
        self.item_vote = Vote(r.vote_frames, r.vote_need, r.min_confidence)
        self.place_vote = Vote(r.vote_frames, r.vote_need, r.min_confidence)
        self.lap_vote = Vote(r.vote_frames, r.vote_need, r.min_confidence)
        self.pow = PowDodge(r)
        self.reset()

    def reset(self) -> None:
        self.pow.reset()
        self.item_vote.reset()
        self.place_vote.reset()
        self.lap_vote.reset()
        self.item: str | None = None
        self.place: int | None = None
        self.lap: int | None = None
        self.phase = BEFORE_TURN
        self.decision = "waiting"
        self.events: list[dict] = []
        self._turn_since: float | None = None
        self._steps: list[tuple[set[str], float]] = []
        self._cooldown_until = -1e9
        self._mushroom_ok_at = -1e9
        self._hop_at = -1e9
        self._drifting_was = False
        self._drag: str | None = None
        self._drag_since = 0.0
        self._stock: str | None = None
        self._stock_count = 0
        self._stock_active = False
        self._stock_since = 0.0

    def pop_events(self) -> list[dict]:
        events, self.events = self.events, []
        return events

    # ------------------------------------------------------------------ road

    def _road(self, steer: float, drifting: bool, clear_prob: float | None, now_s: float) -> bool:
        """Sets the boost phase and returns whether the road is calm."""
        r = self.rules
        clear = clear_prob is not None and clear_prob >= r.clear_threshold
        if abs(steer) >= r.turn_steer or drifting:
            if self._turn_since is None:
                self._turn_since = now_s
            self.phase = MID_TURN if now_s - self._turn_since >= r.mid_turn_s else TURN_ENTRY
        else:
            self._turn_since = None
            self.phase = STRAIGHT if clear else BEFORE_TURN
        return clear and abs(steer) <= r.calm_steer and not drifting

    # --------------------------------------------------------------- presses

    def _note(self, decision: str, now_s: float) -> None:
        self.decision = decision
        self.events.append({"t": round(now_s, 3), "decision": decision, "item": self.item, "place": self.place,
                            "lap": self.lap, "phase": self.phase})

    def _run(self, steps: list[tuple[set[str], float]], decision: str, now_s: float,
             cooldown_s: float | None = None) -> set[str]:
        end = now_s
        self._steps = []
        for actions, length in steps:
            end += length
            self._steps.append((actions, end))
        self._cooldown_until = end + (self.rules.use_cooldown_s if cooldown_s is None else cooldown_s)
        self._note(decision, now_s)
        return set(self._steps[0][0])

    def _tap(self, decision: str, now_s: float, cooldown_s: float | None = None) -> set[str]:
        return self._run([({"item"}, self.rules.tap_s)], decision, now_s, cooldown_s)

    def _boost(self, now_s: float) -> set[str]:
        """A red mushroom press. The next one has to wait out the gap."""
        self._mushroom_ok_at = now_s + self.rules.mushroom_gap_s
        return self._tap("boost", now_s)

    def _throw_back(self, decision: str, now_s: float) -> set[str]:
        r = self.rules
        if self._drag is not None:      # already holding the button: aim, then let go
            steps = [({"item", "item_back"}, r.aim_s), ({"item_back"}, r.release_s)]
        else:
            steps = [({"item_back"}, r.release_s), ({"item", "item_back"}, r.tap_s), ({"item_back"}, r.release_s)]
        self._drag = None
        return self._run(steps, decision, now_s)

    def _let_go(self, decision: str, now_s: float) -> set[str]:
        self._drag = None
        self._cooldown_until = now_s + self.rules.use_cooldown_s
        self._note(decision, now_s)
        return set()

    # ----------------------------------------------------------------- rules

    def update(self, read: HudRead | None, steer: float, drifting: bool, clear_prob: float | None,
               now_s: float, drift_prob: float | None = None) -> set[str]:
        read = read or HudRead()
        shake, event = self.pow.update(read.pow, read.pow_conf, now_s)
        actions = self._update_items(read, steer, drifting, clear_prob, now_s, drift_prob)
        if event is not None:
            self._note(event, now_s)
        return actions | {"trick"} if shake else actions

    def _update_items(self, read: HudRead, steer: float, drifting: bool, clear_prob: float | None,
                      now_s: float, drift_prob: float | None) -> set[str]:
        self.item = self.item_vote.update(read.item, read.item_conf)
        self.place = self.place_vote.update(read.place, read.place_conf)
        self.lap = self.lap_vote.update(read.lap, read.lap_conf)
        calm = self._road(steer, drifting, clear_prob, now_s)
        if drifting and not self._drifting_was:
            self._hop_at = now_s
        self._drifting_was = drifting
        about_to_hop = not drifting and drift_prob is not None and drift_prob >= self.rules.hop_before_prob
        if about_to_hop or now_s - self._hop_at < self.rules.hop_after_s:
            self.phase = HOP                # no mushroom before, during, or right after a hop
        known = self.item if self.item not in (None, ROULETTE, UNKNOWN) else None

        if self._steps:
            while self._steps and now_s >= self._steps[0][1]:
                self._steps.pop(0)
            if self._steps:
                return set(self._steps[0][0])
        if self._drag is not None:
            return self._update_drag(known, calm, now_s)
        if now_s < self._cooldown_until:
            return set()
        if self._stock is not None:
            if known not in (None, EMPTY) and FAMILY.get(known) != self._stock:
                self._stock, self._stock_count = None, 0        # a new item: the old ones are gone
            else:
                return self._update_stock(calm, now_s)
        if known in (None, EMPTY):
            return set()
        return self._decide(known, calm, now_s)

    def _update_drag(self, known: str | None, calm: bool, now_s: float) -> set[str]:
        if known not in (None, EMPTY) and FAMILY.get(known, known) != FAMILY.get(self._drag, self._drag):
            return self._let_go("drag replaced by a new item", now_s)
        if self._drag == "red_shell":
            if self.place is not None and self.place > 1 and calm:
                return self._let_go("fire dragged red forward", now_s)
            return {"item"}
        if now_s - self._drag_since >= self.rules.max_hold_s and calm:
            return self._throw_back(f"max hold: throw {self._drag} back", now_s)
        return {"item"}

    def _update_stock(self, calm: bool, now_s: float) -> set[str]:
        r = self.rules
        family = self._stock
        if family == "mushroom":
            if self.phase not in BOOST_OPEN or now_s < self._mushroom_ok_at:
                return set()
            self._take_one()
            return self._boost(now_s)
        if not self._stock_active:
            self._stock_active, self._stock_since = True, now_s
            return self._tap(f"activate {family} orbit", now_s)
        if family == "red":
            if self.place is not None and self.place > 1 and calm:
                self._take_one()
                return self._tap("fire orbiting red forward", now_s)
            return set()
        if now_s - self._stock_since >= r.max_hold_s and calm:
            self._take_one()
            self._stock_since = now_s
            return self._throw_back(f"max hold: throw one {family} back", now_s)
        return set()

    def _take_one(self) -> None:
        self._stock_count -= 1
        if self._stock_count <= 0:
            self._stock, self._stock_active = None, False

    def _decide(self, item: str, calm: bool, now_s: float) -> set[str]:
        r = self.rules
        if item in STOCK:
            self._stock, self._stock_count = STOCK[item]
            self._stock_active = False
            return self._update_stock(calm, now_s)
        if item in ("banana", "green_shell"):
            return self._start_drag(item, now_s)
        if item == "red_shell":
            if self.place is None:
                return set()
            if self.place == 1:
                return self._start_drag(item, now_s)
            return self._tap("fire red forward", now_s) if calm else set()
        if item == "mushroom":
            if self.phase not in BOOST_OPEN or now_s < self._mushroom_ok_at:
                return set()
            return self._boost(now_s)
        if item == "golden_mushroom":
            if self.phase not in BOOST_OPEN:
                return set()
            return self._tap("golden boost", now_s, r.golden_repeat_s)
        if item == "mega_mushroom" and self.phase == HOP:
            return set()
        if item == "pow":
            self.pow.ignore(now_s)          # its sign shows on our screen too
        if item in IMMEDIATE:
            return self._tap(f"use {item}", now_s)
        if item == "bullet_bill":
            if self.lap is None:
                return set()
            if self.lap >= 2:
                return self._tap("use bullet", now_s)
            if self.place is not None and self.place <= 6:
                return self._tap("use bullet on lap 1", now_s)
            return set()
        if item == "bob_omb":
            if self.place is None:
                return set()
            return self._throw_back("throw bob-omb back", now_s) if self.place <= 3 \
                else self._tap("throw bob-omb forward", now_s)
        return set()

    def _start_drag(self, item: str, now_s: float) -> set[str]:
        self._drag, self._drag_since = item, now_s
        self._note(f"drag {item}", now_s)
        return {"item"}
