import numpy as np
import pytest
from PIL import Image
import yaml
from prefect.testing.utilities import prefect_test_harness


@pytest.fixture(autouse=True, scope="session")
def prefect_server():
    """Run flows against a temporary in-process Prefect server, not 127.0.0.1:4200."""
    with prefect_test_harness():
        yield


@pytest.fixture(autouse=True)
def isolated_mlflow(tmp_path, monkeypatch):
    """Each test gets its own throwaway MLflow DB, so it never touches .env's server."""
    import mlflow
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("EXPERIMENT_NAME", "test_model")
    mlflow.set_tracking_uri(uri)
    yield


CLASS_COLORS = {"red": (220, 30, 30), "green": (30, 220, 30), "blue": (30, 30, 220)}

def _write_dataset(root, *, signal: bool, n_per_class: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    for label, color in CLASS_COLORS.items():
        (root / label).mkdir(parents=True)
        for i in range(n_per_class):
            if signal:
                pixels = np.array(color) + rng.normal(0, 25, (32, 32, 3)) # loc(mean, default to 0), scale(std, default to 1), size (img size)
            else:
                pixels = rng.integers(0, 256, (32, 32, 3))
            img = np.clip(pixels, 0, 255).astype(np.uint8)
            Image.fromarray(img).save(root / label / f"{i:04d}.png")
    return root

@pytest.fixture
def make_dataset(tmp_path):
    """Factory: make_dataset("weak", signal=False) -> path to a 3x20 PNG dataset."""
    def _make(name: str, signal: bool):
        return _write_dataset(tmp_path / name, signal=signal)
    return _make

@pytest.fixture
def make_config(tmp_path):
    def _make(data_uri, registry_name="test_model", **params):
        cfg = {
            "data": {"uri": str(data_uri)},
            "model": {"name": "logistic_regression", "registry_name": registry_name},
            "params": {"C": 1.0, "max_iter": 200, **params},
        }
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(cfg))
        return str(path)
    return _make