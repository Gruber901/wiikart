"""The track list from host/tracks.toml."""
from __future__ import annotations

import pathlib
import tomllib
from dataclasses import dataclass

DEFAULT_PATH = pathlib.Path(__file__).resolve().parents[2] / "tracks.toml"


@dataclass(frozen=True)
class Track:
    id: int
    slug: str
    name: str
    cup: str


def load_tracks(path: pathlib.Path = DEFAULT_PATH) -> dict[str, Track]:
    """Tracks by slug. Ids must be unique because trained models depend on them."""
    with path.open("rb") as f:
        rows = tomllib.load(f)["track"]
    tracks = {r["slug"]: Track(int(r["id"]), r["slug"], r["name"], r["cup"]) for r in rows}
    if len(tracks) != len(rows) or len({t.id for t in tracks.values()}) != len(rows):
        raise ValueError(f"Duplicate track id or slug in {path}")
    return tracks
