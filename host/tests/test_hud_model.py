import numpy as np
import pytest

torch = pytest.importorskip("torch")

from wiikart.ml.hud import CLASSES, CROP_SIZES, CROPS, crop, network_crop  # noqa: E402
from wiikart.ml.hud_model import HudNet, HudReader, load_hud, save_hud  # noqa: E402
from wiikart.ml.items import HudRead  # noqa: E402


def test_crops_stay_inside_the_rectified_picture():
    image = np.zeros((360, 640, 3), np.uint8)
    for field, (x0, y0, x1, y1) in CROPS.items():
        assert crop(image, field).shape == (y1 - y0, x1 - x0, 3)
        w, h = CROP_SIZES[field]
        assert network_crop(image, field).shape == (h, w, 3)


@pytest.mark.parametrize("field", list(CLASSES))
def test_each_field_outputs_its_classes(field):
    w, h = CROP_SIZES[field]
    model = HudNet().eval()
    assert model(torch.zeros(2, 3, h, w), field).shape == (2, len(CLASSES[field]))


def test_reader_round_trip(tmp_path):
    path = tmp_path / "hud.pt"
    save_hud(HudNet(), path, {"note": "test"})
    assert load_hud(path, "cpu")[1] == {"note": "test"}
    read = HudReader(path, "cpu")(np.zeros((360, 640, 3), np.uint8))
    assert isinstance(read, HudRead)
    assert read.item in CLASSES["item"]
    assert read.place is None or 1 <= read.place <= 12
    assert read.lap is None or 1 <= read.lap <= 3
    assert read.pow in (True, False)


def test_recognizer_without_pow_still_loads_and_leaves_pow_unread(tmp_path):
    path = tmp_path / "hud.pt"
    save_hud(HudNet(), path, {}, ["item", "place", "lap"])
    model, _ = load_hud(path, "cpu")
    assert model.trained == {"item", "place", "lap"}
    read = HudReader(path, "cpu")(np.zeros((360, 640, 3), np.uint8))
    assert read.pow is None and read.pow_conf == 0.0


def test_current_recognizer_loads():
    import pathlib
    path = pathlib.Path(__file__).resolve().parents[1] / "models" / "hud.pt"
    if not path.exists():
        pytest.skip("no trained recognizer")
    assert {"item", "place", "lap"} <= load_hud(path, "cpu")[0].trained


def test_model_from_other_classes_is_refused(tmp_path):
    path = tmp_path / "hud.pt"
    save_hud(HudNet(), path, {})
    data = torch.load(path, weights_only=True)
    data["classes"]["lap"] = ["1"]
    torch.save(data, path)
    with pytest.raises(ValueError):
        load_hud(path, "cpu")
