import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from src.ml.models import BoolArray, FloatArray


def _parse_attribute(line: str) -> tuple[str, str]:
    rest = line.strip()[len("@attribute") :].strip()
    if rest[0] in "\"'":
        quote = rest[0]
        end = rest.index(quote, 1)
        return rest[1:end], rest[end + 1 :].strip()
    name, attr_type = rest.split(None, 1)
    return name, attr_type.strip()


def _is_categorical(attr_type: str) -> bool:
    return attr_type.startswith("{") or attr_type.lower() == "string"


def _declared_categories(attr_type: str) -> list[str]:
    return [item.strip().strip("'\"") for item in attr_type.strip("{}").split(",")]


@dataclass(frozen=True)
class Dataset:
    """Raw ARFF content: nothing here has been fitted, scaled or encoded."""

    rows: list[dict[str, str]]
    categorical: dict[str, bool]  # feature name -> is categorical, in file order
    target: FloatArray
    target_labels: list[str]  # empty for numeric targets


def load_arff(path: str | Path) -> Dataset:
    """Read an ARFF file whose last attribute is the target."""
    declarations: list[tuple[str, str]] = []
    records: list[list[str]] = []
    reading_data = False

    with open(path, encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            if reading_data:
                records.append(next(csv.reader([line], quotechar="'", skipinitialspace=True)))
            elif line.lower().startswith("@attribute"):
                declarations.append(_parse_attribute(line))
            elif line.lower().startswith("@data"):
                reading_data = True

    *features, (_, target_type) = declarations
    names = [name for name, _ in features]
    raw_target = [record[-1] for record in records]
    target_labels: list[str] = []
    if target_type.startswith("{"):
        target_labels = _declared_categories(target_type)
    elif _is_categorical(target_type):
        target_labels = sorted(set(raw_target))

    return Dataset(
        rows=[dict(zip(names, record, strict=False)) for record in records],
        categorical={name: _is_categorical(attr_type) for name, attr_type in features},
        target=np.array(
            [target_labels.index(v) if target_labels else float(v) for v in raw_target],
            dtype=float,
        ),
        target_labels=target_labels,
    )


@dataclass
class DatasetEncoder:
    """One-hot encoding for categories and z-score for numbers, learned by ``fit``.

    Fit it on training rows only. A category not seen in ``fit`` is encoded as all zeros;
    the API never relies on this because the request schema rejects unknown categories.
    """

    categorical_values: dict[str, list[str]]  # only categorical features
    feature_names: list[str]  # raw names, in column order
    numeric_mask: BoolArray  # over encoded columns
    mean: FloatArray
    std: FloatArray

    @classmethod
    def fit(cls, rows: Sequence[Mapping[str, object]], categorical: Mapping[str, bool]) -> Self:
        categorical_values = {
            name: sorted({str(row[name]) for row in rows})
            for name, is_categorical in categorical.items()
            if is_categorical
        }
        numeric_mask: list[bool] = []
        for name in categorical:
            numeric_mask += [False] * len(categorical_values[name]) if categorical[name] else [True]

        encoder = cls(
            categorical_values=categorical_values,
            feature_names=list(categorical),
            numeric_mask=np.array(numeric_mask, dtype=bool),
            mean=np.zeros(sum(numeric_mask)),
            std=np.ones(sum(numeric_mask)),
        )
        numbers = encoder.transform(rows)[:, encoder.numeric_mask]
        encoder.mean = numbers.mean(axis=0)
        std = numbers.std(axis=0)
        encoder.std = np.where(std == 0, 1.0, std)
        return encoder

    def transform(self, rows: Sequence[Mapping[str, object]]) -> FloatArray:
        encoded: list[list[float]] = []
        for row in rows:
            values: list[float] = []
            for name in self.feature_names:
                if name in self.categorical_values:
                    current = str(row[name])
                    values += [float(current == v) for v in self.categorical_values[name]]
                else:
                    values.append(float(str(row[name])))
            encoded.append(values)
        matrix = np.array(encoded, dtype=float)
        matrix[:, self.numeric_mask] = (matrix[:, self.numeric_mask] - self.mean) / self.std
        return matrix
