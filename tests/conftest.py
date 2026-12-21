from dataclasses import dataclass

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src.ml.models import BoolArray, FloatArray
from src.ml.preprocessing import DatasetEncoder, load_arff
from src.ml.trainer import CREDIT_FILE, DATA_DIR, WINE_FILE


@dataclass
class Split:
    x_train: FloatArray
    x_test: FloatArray
    y_train: FloatArray
    y_test: FloatArray
    numeric_mask: BoolArray


def _load_split(filename: str) -> Split:
    dataset = load_arff(DATA_DIR / filename)
    train, test = train_test_split(np.arange(len(dataset.rows)), test_size=0.2, random_state=0)
    train_rows = [dataset.rows[i] for i in train]
    encoder = DatasetEncoder.fit(train_rows, dataset.categorical)
    return Split(
        x_train=encoder.transform(train_rows),
        x_test=encoder.transform([dataset.rows[i] for i in test]),
        y_train=dataset.target[train],
        y_test=dataset.target[test],
        numeric_mask=encoder.numeric_mask,
    )


@pytest.fixture(scope="session")
def credit() -> Split:
    return _load_split(CREDIT_FILE)


@pytest.fixture(scope="session")
def wine() -> Split:
    return _load_split(WINE_FILE)
