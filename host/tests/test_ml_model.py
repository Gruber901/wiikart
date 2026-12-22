"""Model tests. These run in host/.venv-ml and are skipped where torch is not installed."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from wiikart.ml.model import DriverNet, TRACK_CAPACITY, load_model, save_model, steer_to_bin  # noqa: E402
from wiikart.ml.policy import BUTTON_OUTPUTS, STEER_BINS, STEER_CENTERS  # noqa: E402


def test_model_output_shapes():
    model = DriverNet().eval()
    steer, buttons, clear = model(torch.zeros(2, 12, 90, 160), torch.tensor([0, TRACK_CAPACITY - 1]))
    assert steer.shape == (2, STEER_BINS) and buttons.shape == (2, len(BUTTON_OUTPUTS)) and clear.shape == (2, 1)


def test_a_driver_without_the_clear_output_still_loads(tmp_path):
    state = {k: v for k, v in DriverNet().state_dict().items() if not k.startswith("clear.")}
    path = tmp_path / "before.pt"
    torch.save({"state": state, "info": {"epoch": 3}}, path)
    _, info = load_model(path, "cpu")
    assert info["epoch"] == 3 and info["has_clear"] is False


def test_a_model_with_the_earlier_clear_output_drives_with_wheelies_off(tmp_path):
    state = {k: v for k, v in DriverNet().state_dict().items() if not k.startswith("clear.")}
    state["clear.weight"], state["clear.bias"] = torch.zeros(1, 128), torch.zeros(1)
    path = tmp_path / "earlier.pt"
    torch.save({"state": state, "info": {"clear_threshold": 0.9}}, path)
    _, info = load_model(path, "cpu")
    assert info["has_clear"] is False and "clear_threshold" not in info


def test_steering_classes_cover_the_range():
    assert steer_to_bin([-1.0, 0.0, 1.0]).tolist() == [0, 7, 14]


def test_save_and_load(tmp_path):
    model = DriverNet().eval()
    path = tmp_path / "m.pt"
    save_model(model, path, {"epoch": 1})
    loaded, info = load_model(path, "cpu")
    assert info["epoch"] == 1
    x = torch.rand(1, 12, 90, 160), torch.tensor([1])
    with torch.inference_mode():
        assert torch.allclose(model(*x)[0], loaded(*x)[0])


def test_training_can_learn_a_known_steering_rule():
    """A bright bar's position sets the steering, as a small end-to-end overfit check."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n = 96
    columns = rng.integers(10, 150, n)
    frames = np.zeros((n, 12, 90, 160), dtype=np.float32)
    for i, col in enumerate(columns):
        frames[i, :, :, col - 6:col + 6] = 1.0
    steer = (columns - 80) / 70
    x = torch.from_numpy(frames).to(device)
    y = torch.from_numpy(steer_to_bin(steer)).to(device)
    track = torch.zeros(n, dtype=torch.long, device=device)
    model = DriverNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for _ in range(120):
        model.train()
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x, track)[0], y)
        loss.backward()
        opt.step()
    model.eval()
    with torch.inference_mode():
        predicted = STEER_CENTERS[model(x, track)[0].argmax(1).cpu().numpy()]
    assert np.abs(predicted - steer).mean() < 0.12


def test_a_model_from_the_older_network_gives_a_clear_error(tmp_path):
    state = DriverNet().state_dict()
    state["body.0.weight"] = torch.zeros(256, 1461)
    path = tmp_path / "old.pt"
    torch.save({"state": state, "info": {}}, path)
    with pytest.raises(ValueError, match="retrain"):
        load_model(path, "cpu")
