import pytest

from mlengine import ConfigurationError, ExperimentConfig


def test_valid_config_defaults():
    cfg = ExperimentConfig(task="classification", dataset="data.csv", target="churn")
    assert cfg.test_size == 0.2
    assert cfg.resolved_metric == "f1"
    assert cfg.random_state == 42


def test_regression_default_metric():
    cfg = ExperimentConfig(task="regression", dataset="data.csv", target="price")
    assert cfg.resolved_metric == "r2"


def test_metric_is_lowercased():
    cfg = ExperimentConfig(
        task="classification", dataset="data.csv", target="churn", metric="RECALL"
    )
    assert cfg.metric == "recall"


def test_invalid_task_raises():
    with pytest.raises(ConfigurationError):
        ExperimentConfig(task="clustering", dataset="data.csv", target="x")


@pytest.mark.parametrize("bad_size", [0, 1, -0.1, 1.5])
def test_invalid_test_size_raises(bad_size):
    with pytest.raises(ConfigurationError):
        ExperimentConfig(task="classification", dataset="d.csv", target="x", test_size=bad_size)


def test_incompatible_metric_raises():
    with pytest.raises(ConfigurationError):
        ExperimentConfig(
            task="classification", dataset="d.csv", target="x", metric="r2"
        )
    with pytest.raises(ConfigurationError):
        ExperimentConfig(
            task="regression", dataset="d.csv", target="x", metric="recall"
        )


def test_unknown_metric_raises():
    with pytest.raises(ConfigurationError):
        ExperimentConfig(task="classification", dataset="d.csv", target="x", metric="bogus")


def test_invalid_cv_folds():
    with pytest.raises(ConfigurationError):
        ExperimentConfig(task="classification", dataset="d.csv", target="x", cv_folds=1)


def test_to_dict_roundtrip():
    cfg = ExperimentConfig(task="regression", dataset="d.csv", target="y", metric="mae")
    data = cfg.to_dict()
    cfg2 = ExperimentConfig(**data)
    assert cfg2 == cfg
