import csv
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.ml.modelos import (
    BayesUnivariado,
    KNNClassificador,
    KNNRegressor,
    MLPRegressor,
    Perceptron,
    RegressaoLinearMultipla,
)
from src.ml.preprocessing import DatasetEncoder, load_arff_with_encoder

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
BENCHMARKS_DIR = ROOT_DIR / "benchmarks"
ARTIFACTS_PATH = ROOT_DIR / "artifacts" / "model_bundle.pkl"


@dataclass
class ModelBundle:
    credit_encoder: DatasetEncoder
    credit_models: dict[str, Any]
    wine_encoder: DatasetEncoder
    wine_models: dict[str, Any]


def train_models(
    data_dir: Path = DATA_DIR,
    mlp_epochs: int = 80,
) -> ModelBundle:
    x_credit, y_credit, credit_encoder = load_arff_with_encoder(
        data_dir / "classificacao_credito.arff"
    )
    credit_models = {
        "knn": KNNClassificador(k=7, distancia="euclidiana").fit(x_credit, y_credit),
        "bayes": BayesUnivariado(colunas_binarias=~credit_encoder.numeric_mask).fit(
            x_credit, y_credit
        ),
        "perceptron": Perceptron(taxa_aprendizado=0.01, epocas=100, semente=42).fit(
            x_credit, y_credit
        ),
    }

    x_wine, y_wine, wine_encoder = load_arff_with_encoder(data_dir / "wine_quality.arff")
    wine_models = {
        "mlp": MLPRegressor(
            camadas_ocultas=(64, 32),
            ativacao="tanh",
            taxa_aprendizado=0.01,
            epocas=mlp_epochs,
            tamanho_lote=64,
            momento=0.9,
            l2=1e-4,
            semente=42,
        ).fit(x_wine, y_wine),
        "knn": KNNRegressor(k=9, distancia="manhattan").fit(x_wine, y_wine),
        "linear_regression": RegressaoLinearMultipla().fit(x_wine, y_wine),
    }

    return ModelBundle(
        credit_encoder=credit_encoder,
        credit_models=credit_models,
        wine_encoder=wine_encoder,
        wine_models=wine_models,
    )


def save_bundle(bundle: ModelBundle, path: Path = ARTIFACTS_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(bundle, fh)
    return path


def load_or_train_bundle(
    artifacts_path: Path = ARTIFACTS_PATH,
    data_dir: Path = DATA_DIR,
    mlp_epochs: int = 80,
) -> ModelBundle:
    if artifacts_path.exists():
        with open(artifacts_path, "rb") as fh:
            return pickle.load(fh)
    bundle = train_models(data_dir=data_dir, mlp_epochs=mlp_epochs)
    save_bundle(bundle, path=artifacts_path)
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
        "perceptron_experiments": _read_csv("classificacao_perceptron.csv")[:10],
        "mlp_topologies": _read_csv("regressao_mlp_topologias.csv")[:10],
    }


if __name__ == "__main__":
    trained = train_models()
    out = save_bundle(trained)
    print(f"Saved trained NumPy models to {out}")
