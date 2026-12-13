import numpy as np
import pytest

from rul import baseline
from rul.data import load_split
from rul.metrics import nasa_score, rmse
from rul.train import main


def test_metrics():
    assert rmse([10, 20], [10, 20]) == 0
    # a late prediction is penalised more than an equally early one
    assert nasa_score([50], [60]) > nasa_score([50], [40])


def test_gbm_beats_predicting_the_mean(data_dir):
    train, test, true_rul = load_split(data_dir)
    bundle = baseline.train_baseline(train, "gbm")
    model_rmse = baseline.evaluate(bundle, test, true_rul)["rmse"]
    mean_rmse = rmse(true_rul, np.full_like(true_rul, train["rul"].mean(), dtype=float))
    assert model_rmse < mean_rmse


def test_cli_writes_model_and_results(data_dir, tmp_path):
    res = main(["--data", str(data_dir), "--model", "ridge", "--out", str(tmp_path)])
    assert (tmp_path / "FD001_ridge.joblib").exists()
    assert res["test_rmse"] > 0


def test_lstm_runs(data_dir):
    pytest.importorskip("torch")
    from rul import lstm

    train, test, _ = load_split(data_dir)
    bundle = lstm.train_lstm(train, window=20, epochs=1)
    pred = lstm.predict_last(bundle, test)
    assert pred.shape == (test["unit"].nunique(),)
