from mlflow import MlflowClient

from pipeline import flow
from pipeline.config import Config
import pandas as pd
import yaml

def flat_params(d: dict) -> dict:
    """{'params.C': '1.0', ...}: same flattening as the flow, as strings like MLflow stores them."""
    flat = pd.json_normalize(d).iloc[0].to_dict()
    return {k: str(v) for k, v in flat.items() if k.startswith("params.")}

def test_train_flow(make_dataset, make_config):
    # Crate dataset
    dataset = make_dataset("strong", signal=True)
    # Crate config and return config's file path
    config_path = make_config(dataset)
    with open(config_path) as f:
        cfg = Config(**yaml.safe_load(f))
    cfg = flat_params(cfg.model_dump())
    flow.train(config_path)
    client = MlflowClient()
    runs = client.search_runs(
        client.get_experiment_by_name("test_model").experiment_id)
    # assert an experiment has only 1 run
    assert len(runs) == 1
    run = runs[0]
    # assert equal to check if that only run's status is "FINISHED"
    assert run.info.status == "FINISHED"
    for m in ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]:
        assert m in run.data.metrics
    assert str(client.get_model_version_by_alias("test_model", "champion").version) == "1"
    # Check params
    params = {k: v for k, v in run.data.params.items() if k.startswith("params.")}
    assert params == cfg
    # Check artifact
