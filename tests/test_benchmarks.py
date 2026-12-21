import numpy as np

from benchmarks.run import credit_table, cross_validate, score_wine, wine_folds, wine_table
from src.ml.models import LinearRegression
from src.ml.trainer import ROOT_DIR


def test_readme_tables_match_the_csv_files():
    readme = (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    assert credit_table() in readme
    assert wine_table() in readme


def test_grouped_folds_never_share_rows_and_plain_folds_do():
    def shared_rows(fold) -> int:
        raw_train = (fold.x_train * fold.encoder.std + fold.encoder.mean).round(6)
        raw_test = (fold.x_test * fold.encoder.std + fold.encoder.mean).round(6)
        train = set(map(tuple, raw_train))
        return sum(tuple(row) in train for row in raw_test)

    grouped, plain = wine_folds()
    assert [shared_rows(fold) for fold in grouped] == [0] * 5
    assert min(shared_rows(fold) for fold in plain) > 100

    for fold in grouped:  # scaler fitted on the training fold only
        np.testing.assert_allclose(fold.x_train.mean(axis=0), 0.0, atol=1e-9)
        assert np.abs(fold.x_test.mean(axis=0)).max() > 1e-3


def test_cross_validation_reports_mean_and_deviation():
    folds, _ = wine_folds()
    row = cross_validate("linear", lambda _: LinearRegression(), folds, score_wine)
    assert 0.2 < row["R² media"] < 0.4
    assert row["R² desvio"] > 0
