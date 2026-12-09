import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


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


@dataclass
class DatasetEncoder:
    """Encodes raw feature dicts consistently with the ARFF training matrix and Z-score stats."""

    raw_features: list[tuple[str, bool]]  # (name, is_categorical)
    categorical_values: dict[str, list[str]]
    feature_names: list[str]
    numeric_mask: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    target_labels: list[str] | None = None

    def transform_one(self, payload: dict[str, object]) -> np.ndarray:
        row: list[float] = []
        for name, is_cat in self.raw_features:
            value = payload[name]
            if is_cat:
                str_val = str(value)
                for cat in self.categorical_values[name]:
                    row.append(1.0 if str_val == cat else 0.0)
            else:
                row.append(float(value))
        vec = np.array([row], dtype=float)
        vec[:, self.numeric_mask] = (vec[:, self.numeric_mask] - self.mean) / self.std
        return vec


def load_arff_with_encoder(path: str | Path) -> tuple[np.ndarray, np.ndarray, DatasetEncoder]:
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

    columns: list[list[float]] = []
    feature_names: list[str] = []
    numeric_flags: list[bool] = []
    raw_features: list[tuple[str, bool]] = []
    categorical_values: dict[str, list[str]] = {}

    for idx, (name, attr_type) in enumerate(declarations[:-1]):
        values = [row[idx] for row in records]
        if _is_categorical(attr_type):
            raw_features.append((name, True))
            cats = sorted(set(values))
            categorical_values[name] = cats
            for cat in cats:
                columns.append([1.0 if v == cat else 0.0 for v in values])
                feature_names.append(f"{name}={cat}")
                numeric_flags.append(False)
        else:
            raw_features.append((name, False))
            columns.append([float(v) for v in values])
            feature_names.append(name)
            numeric_flags.append(True)

    _, target_type = declarations[-1]
    target_values = [row[-1] for row in records]
    target_labels: list[str] | None = None
    if _is_categorical(target_type):
        target_labels = (
            _declared_categories(target_type)
            if target_type.startswith("{")
            else sorted(set(target_values))
        )
        y = np.array([target_labels.index(v) for v in target_values], dtype=float)
    else:
        y = np.array([float(v) for v in target_values], dtype=float)

    x_raw = np.array(columns, dtype=float).T
    numeric_mask = np.array(numeric_flags, dtype=bool)

    mean = x_raw[:, numeric_mask].mean(axis=0)
    std = x_raw[:, numeric_mask].std(axis=0)
    std[std == 0] = 1.0

    x_scaled = x_raw.copy()
    x_scaled[:, numeric_mask] = (x_scaled[:, numeric_mask] - mean) / std

    encoder = DatasetEncoder(
        raw_features=raw_features,
        categorical_values=categorical_values,
        feature_names=feature_names,
        numeric_mask=numeric_mask,
        mean=mean,
        std=std,
        target_labels=target_labels,
    )
    return x_scaled, y, encoder
