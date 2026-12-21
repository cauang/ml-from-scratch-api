import numpy as np

from src.ml.preprocessing import DatasetEncoder, load_arff

ARFF = """% comment
@RELATION toy
@ATTRIBUTE 'house type' STRING
@ATTRIBUTE size REAL
@ATTRIBUTE constant REAL
@ATTRIBUTE class {good, 'very bad'}
@DATA
'big, old',10,3,good
flat,20,3,'very bad'
flat,30,3,good
"""
CATEGORICAL = {"color": True, "size": False}


def test_load_arff_reads_quotes_types_and_labels(tmp_path):
    path = tmp_path / "toy.arff"
    path.write_text(ARFF, encoding="utf-8")
    dataset = load_arff(path)
    assert dataset.categorical == {"house type": True, "size": False, "constant": False}
    assert dataset.rows[0] == {"house type": "big, old", "size": "10", "constant": "3"}
    assert dataset.target_labels == ["good", "very bad"]
    assert dataset.target.tolist() == [0.0, 1.0, 0.0]

    encoder = DatasetEncoder.fit(dataset.rows, dataset.categorical)
    encoded = encoder.transform(dataset.rows)
    assert encoded[:, :2].tolist() == [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    np.testing.assert_allclose(encoded[:, 2].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(encoded[:, 2].std(), 1.0)
    assert encoded[:, 3].tolist() == [0.0, 0.0, 0.0]  # constant column: no division by zero


def test_encoder_only_uses_statistics_from_the_fitted_rows():
    train = [{"color": "red", "size": 1.0}, {"color": "blue", "size": 3.0}]
    encoder = DatasetEncoder.fit(train, CATEGORICAL)
    # Training mean 2 and std 1; "green" was never seen, so its one-hot block is empty.
    encoded = encoder.transform([{"color": "green", "size": 102.0}])
    assert encoded.tolist() == [[0.0, 0.0, 100.0]]
