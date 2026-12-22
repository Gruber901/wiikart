"""Key bindings: which held keys mean which controller actions."""
from __future__ import annotations

from typing import Callable, Mapping, Sequence


class Bindings:
    def __init__(self, keys: Mapping[str, Sequence[str]], key_code: Callable[[str], int]) -> None:
        self.codes: dict[str, list[int]] = {}
        for action, names in keys.items():
            try:
                self.codes[action] = [key_code(name) for name in names]
            except ValueError as e:
                raise ValueError(f"Bad key name for '{action}' in config.toml: {names}") from e

    def actions(self, is_down: Callable[[int], bool]) -> set[str]:
        return {a for a, codes in self.codes.items() if any(is_down(c) for c in codes)}
