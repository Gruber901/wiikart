"""Small recognizer for the HUD: one little network each for the item, place, lap and POW-sign crops."""
from __future__ import annotations

import pathlib

import numpy as np
import torch
from torch import nn

from .hud import CLASSES, network_crop
from .items import UNKNOWN, HudRead


def _branch(classes: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    channels = 3
    for out in (16, 32, 48, 64):
        layers += [nn.Conv2d(channels, out, 3, padding=1, bias=False), nn.BatchNorm2d(out),
                   nn.SiLU(inplace=True), nn.MaxPool2d(2)]
        channels = out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Dropout(0.2),
                         nn.Linear(64 * 4, classes))


class HudNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fields = nn.ModuleDict({field: _branch(len(names)) for field, names in CLASSES.items()})

    def forward(self, x: torch.Tensor, field: str) -> torch.Tensor:
        """x: B x 3 x H x W in 0..1."""
        return self.fields[field](x - 0.5)


def save_hud(model: HudNet, path: pathlib.Path, info: dict, fields=None) -> None:
    """Saves the branches for `fields` (default: all). Untrained branches are left out."""
    fields = list(CLASSES) if fields is None else list(fields)
    state = {k: v for k, v in model.state_dict().items() if k.split(".")[1] in fields}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state": state, "info": info, "classes": {k: list(CLASSES[k]) for k in fields}}, tmp)
    tmp.replace(path)


def load_hud(path: pathlib.Path, device: str | torch.device) -> tuple[HudNet, dict]:
    """A file without some readings (for example from before POW reading) still loads; those stay unread."""
    data = torch.load(path, map_location=device, weights_only=True)
    saved = data["classes"]
    if any(field not in CLASSES or list(CLASSES[field]) != names for field, names in saved.items()):
        raise ValueError(f"{path.name} was trained on different item classes: retrain with tools/train_hud.py")
    model = HudNet().to(device)
    result = model.load_state_dict(data["state"], strict=False)
    if result.unexpected_keys or any(k.split(".")[1] in saved for k in result.missing_keys):
        raise ValueError(f"{path.name} does not match the recognizer: retrain with tools/train_hud.py")
    model.trained = set(saved)
    model.eval()
    return model, data["info"]


class HudReader:
    """Reads one rectified 640x360 BGR picture."""

    def __init__(self, path: pathlib.Path, device: str | torch.device) -> None:
        self.device = device
        self.model, self.info = load_hud(path, device)

    def _field(self, image: np.ndarray, field: str) -> tuple[str, float]:
        x = torch.from_numpy(network_crop(image, field).transpose(2, 0, 1).copy())[None].to(self.device).float() / 255
        probs = torch.softmax(self.model(x, field), 1)[0]
        best = int(probs.argmax())
        return CLASSES[field][best], float(probs[best])

    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> HudRead:
        item, item_conf = self._field(image, "item")
        place, place_conf = self._field(image, "place")
        lap, lap_conf = self._field(image, "lap")
        pow, pow_conf = self._field(image, "pow") if "pow" in self.model.trained else (None, 0.0)
        return HudRead(item, item_conf,
                       None if place == UNKNOWN else int(place), place_conf,
                       None if lap == UNKNOWN else int(lap), lap_conf,
                       None if pow is None else pow == "pow", pow_conf)
