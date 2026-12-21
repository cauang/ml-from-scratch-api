import argparse
import csv
import logging
from pathlib import Path
from typing import Any

from src.ml.artifacts import ModelBundle, load_bundle, save_bundle, training_fingerprint
from src.ml.models import (
    BoolArray,
    KNNClassifier,
    KNNRegressor,
    LinearRegression,
    MixedNaiveBayes,
    MLPRegressor,
    Perceptron,
)
from src.ml.preprocessing import DatasetEncoder, load_arff

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
BENCHMARKS_DIR = ROOT_DIR / "benchmarks"
ARTIFACTS_PATH = ROOT_DIR / "artifacts" / "model_bundle.pkl"
CREDIT_FILE = "classificacao_credito.arff"
WINE_FILE = "wine_quality.arff"
MLP_EPOCHS = 200


def build_credit_models(numeric_mask: BoolArray) -> dict[str, Any]:
    """Unfitted credit models, exactly as served by the API and measured in the benchmark."""
    return {
        "knn": KNNClassifier(k=7, metric="euclidean"),
        "bayes": MixedNaiveBayes(binary_columns=~numeric_mask),
        "perceptron": Perceptron(learning_rate=0.01, epochs=100, seed=42),
    }


def build_wine_models(mlp_epochs: int = MLP_EPOCHS) -> dict[str, Any]:
    """Unfitted wine models, exactly as served by the API and measured in the benchmark."""
    return {
        "mlp": MLPRegressor(
            hidden_layers=(64, 32),
            activation="tanh",
            learning_rate=0.01,
            epochs=mlp_epochs,
            batch_size=64,
            seed=42,
        ),
        "knn": KNNRegressor(k=9, metric="manhattan"),
        "linear_regression": LinearRegression(),
    }


def train_models(data_dir: Path = DATA_DIR, mlp_epochs: int = MLP_EPOCHS) -> ModelBundle:
    credit = load_arff(data_dir / CREDIT_FILE)
    credit_encoder = DatasetEncoder.fit(credit.rows, credit.categorical)
    credit_features = credit_encoder.transform(credit.rows)
    credit_models = build_credit_models(credit_encoder.numeric_mask)
    for model in credit_models.values():
        model.fit(credit_features, credit.target)

    wine = load_arff(data_dir / WINE_FILE)
    wine_encoder = DatasetEncoder.fit(wine.rows, wine.categorical)
    wine_features = wine_encoder.transform(wine.rows)
    wine_models = build_wine_models(mlp_epochs)
    for model in wine_models.values():
        model.fit(wine_features, wine.target)

    return ModelBundle(
        credit_encoder=credit_encoder,
        credit_labels=credit.target_labels,
        credit_models=credit_models,
        wine_encoder=wine_encoder,
        wine_models=wine_models,
    )


def load_or_train_bundle(
    artifacts_path: Path = ARTIFACTS_PATH,
    data_dir: Path = DATA_DIR,
    mlp_epochs: int = MLP_EPOCHS,
) -> ModelBundle:
    fingerprint = training_fingerprint(data_dir, mlp_epochs)
    bundle = load_bundle(artifacts_path, fingerprint)
    if bundle is None:
        bundle = train_models(data_dir=data_dir, mlp_epochs=mlp_epochs)
        try:
            save_bundle(bundle, artifacts_path, fingerprint)
        except OSError as exc:  # read-only filesystem: serve from memory
            logger.warning("Could not cache the trained models: %s", exc)
    return bundle


def load_benchmarks(benchmarks_dir: Path = BENCHMARKS_DIR) -> dict[str, list[dict[str, Any]]]:
    def _read_csv(filename: str) -> list[dict[str, Any]]:
        file_path = benchmarks_dir / filename
        if not file_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with open(file_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                parsed: dict[str, Any] = {}
                for k, v in row.items():
                    try:
                        parsed[k] = round(float(v), 4)
                    except (ValueError, TypeError):
                        parsed[k] = v
                rows.append(parsed)
        return rows

    return {
        "credit_classification": _read_csv("classificacao_credito.csv"),
        "wine_regression": _read_csv("regressao_vinho.csv"),
        "perceptron_experiments": _read_csv("classificacao_perceptron.csv"),
        "mlp_topologies": _read_csv("regressao_mlp_topologias.csv"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train every model and save the bundle.")
    parser.add_argument("--output", type=Path, default=ARTIFACTS_PATH)
    output: Path = parser.parse_args().output
    save_bundle(train_models(), output, training_fingerprint(DATA_DIR, MLP_EPOCHS))
    print(f"Saved trained NumPy models to {output}")


if __name__ == "__main__":
    main()
