import pytest
from pipeline import flow
from mlflow import MlflowClient

def test_train_flow(make_dataset, make_config):
    # Crate dataset
    dataset = make_dataset("strong", signal=True)
    # Crate config and return config's file path
    config_path = make_config(dataset)
    flow.train(config_path)
    client = MlflowClient()
    runs = client.search_runs(client.get_experiment_by_name("test_model").experiment_id)
    run = runs[0]
    for m in ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]:
        assert m in run.data.metrics
    assert str(client.get_model_version_by_alias("test_model", "champion").version) == "1"