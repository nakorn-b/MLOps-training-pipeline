"""Champion/challenger gating in register: a new version becomes @champion only
if its test_f1 beats the current champion's."""
from mlflow import MlflowClient

from pipeline import flow

REGISTRY = "test_model"


def get_champion_version() -> str:
    return str(MlflowClient().get_model_version_by_alias(REGISTRY, "champion").version)


def get_f1_by_run_id(version: str) -> float:
    client = MlflowClient()
    run_id = client.get_model_version(REGISTRY, version).run_id
    return client.get_run(run_id).data.metrics["test_f1"]


def test_better_challenger_is_promoted(make_dataset, make_config):
    # v1: random pixels, so the model can only guess.
    flow.train(make_config(make_dataset("weak", signal=False), registry_name=REGISTRY))
    assert get_champion_version() == "1"

    # v2: one solid colour per class, easy to separate.
    flow.train(make_config(make_dataset("strong", signal=True), registry_name=REGISTRY))
    assert get_f1_by_run_id("2") > get_f1_by_run_id("1"), "fixture datasets no longer give different f1"
    assert get_champion_version() == "2"


def test_worse_challenger_is_not_promoted(make_dataset, make_config):
    flow.train(make_config(make_dataset("strong", signal=True), registry_name=REGISTRY))
    assert get_champion_version() == "1"

    flow.train(make_config(make_dataset("weak", signal=False), registry_name=REGISTRY))
    assert get_f1_by_run_id("1") > get_f1_by_run_id("2"), "fixture datasets no longer give different f1"
    assert get_champion_version() == "1"
