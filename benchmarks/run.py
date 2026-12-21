"""Reproduce every benchmark CSV and figure of the project.

    python -m benchmarks.run            # main tables: from scratch, scikit-learn, baselines
    python -m benchmarks.run --sweeps   # also the Perceptron and MLP hyperparameter sweeps

Folds and models use fixed seeds, so everything but the timing columns is deterministic for
a given set of library versions. The encoder is fitted inside each training fold.
"""

import argparse
import csv
import time
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import matplotlib
import numpy as np
from sklearn import metrics
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import Perceptron as SkPerceptron
from sklearn.model_selection import GroupKFold, KFold, RepeatedStratifiedKFold
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPRegressor as SkMLPRegressor
from sklearn.preprocessing import StandardScaler

from src.ml.models import FloatArray, KNNClassifier, KNNRegressor, MLPRegressor, Perceptron
from src.ml.preprocessing import Dataset, DatasetEncoder, load_arff
from src.ml.trainer import (
    BENCHMARKS_DIR,
    CREDIT_FILE,
    DATA_DIR,
    ROOT_DIR,
    WINE_FILE,
    build_credit_models,
    build_wine_models,
)

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

FIGURES_DIR = ROOT_DIR / "docs" / "figures"
SEED = 42
FOLDS = 5
CREDIT_REPEATS = 10

SCRATCH, SKLEARN, BASELINE = "numpy", "scikit-learn", "baseline"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"


@dataclass
class Fold:
    encoder: DatasetEncoder
    x_train: FloatArray
    y_train: FloatArray
    x_test: FloatArray
    y_test: FloatArray


Metrics = dict[str, float]
Row = dict[str, Any]
ModelFactory = Callable[[DatasetEncoder], Any]


def make_folds(dataset: Dataset, splits: Iterable[tuple[Any, Any]]) -> list[Fold]:
    folds = []
    for train, test in splits:
        train_rows = [dataset.rows[i] for i in train]
        encoder = DatasetEncoder.fit(train_rows, dataset.categorical)
        folds.append(
            Fold(
                encoder=encoder,
                x_train=encoder.transform(train_rows),
                y_train=dataset.target[train],
                x_test=encoder.transform([dataset.rows[i] for i in test]),
                y_test=dataset.target[test],
            )
        )
    return folds


def cross_validate(
    label: str,
    factory: ModelFactory,
    folds: list[Fold],
    score: Callable[[Fold, Any, FloatArray], Metrics],
) -> Row:
    """Return "<metric> media" and "<metric> desvio" (sample std) over the folds."""
    results: list[Metrics] = []
    for fold in folds:
        model = factory(fold.encoder)
        start = time.perf_counter()
        model.fit(fold.x_train, fold.y_train)
        fitted = time.perf_counter()
        predicted = model.predict(fold.x_test)
        finished = time.perf_counter()
        if not np.isfinite(predicted).all():
            raise FloatingPointError(f"{label} produced non-finite predictions")
        result = score(fold, model, predicted)
        result["Tempo Treino (s)"] = fitted - start
        result["Tempo Teste (s)"] = finished - fitted
        results.append(result)

    row: Row = {}
    for name in results[0]:
        values = [result[name] for result in results]
        row[f"{name} media"] = float(np.mean(values))
        row[f"{name} desvio"] = float(np.std(values, ddof=1))
    main_metric = next(iter(results[0]))
    print(
        f"  {label:<44} {main_metric} {row[f'{main_metric} media']:.4f}"
        f" ± {row[f'{main_metric} desvio']:.4f}",
        flush=True,
    )
    return row


# ---------------------------------------------------------------------------- credit


class SklearnMixedNaiveBayes:
    """GaussianNB on the numeric columns combined with a discrete NB on the one-hot ones."""

    def __init__(self, encoder: DatasetEncoder, one_column_per_attribute: bool) -> None:
        self.numeric = encoder.numeric_mask
        self.sizes = [len(values) for values in encoder.categorical_values.values()]
        self.one_column_per_attribute = one_column_per_attribute

    def _discrete(self, features: FloatArray) -> Any:
        one_hot = features[:, ~self.numeric]
        if not self.one_column_per_attribute:
            return one_hot
        blocks = np.split(one_hot, np.cumsum(self.sizes)[:-1], axis=1)
        if any((block.sum(axis=1) != 1).any() for block in blocks):
            raise ValueError("category absent from the training fold")
        return np.column_stack([block.argmax(axis=1) for block in blocks])

    def fit(self, features: FloatArray, target: FloatArray) -> Self:
        discrete = (
            CategoricalNB(alpha=1.0, min_categories=self.sizes)
            if self.one_column_per_attribute
            else BernoulliNB(alpha=1.0)
        )
        self.gaussian = GaussianNB().fit(features[:, self.numeric], target)
        self.discrete = discrete.fit(self._discrete(features), target)
        return self

    def predict(self, features: FloatArray) -> Any:
        scores = (
            self.gaussian.predict_joint_log_proba(features[:, self.numeric])
            + self.discrete.predict_joint_log_proba(self._discrete(features))
            - np.log(self.gaussian.class_prior_)
        )
        return scores.argmax(axis=1)


def score_credit(fold: Fold, _: Any, predicted: FloatArray) -> Metrics:
    def macro(metric: Any) -> float:
        return float(metric(fold.y_test, predicted, average="macro", zero_division=0))

    return {
        "Acurácia": float(metrics.accuracy_score(fold.y_test, predicted)),
        # Macro averages: "Recall" is therefore the balanced accuracy.
        "Precisão": macro(metrics.precision_score),
        "Recall": macro(metrics.recall_score),
        "F1-Score": macro(metrics.f1_score),
        "Recall mau pagador": float(metrics.recall_score(fold.y_test, predicted)),
    }


def score_perceptron(fold: Fold, model: Any, predicted: FloatArray) -> Metrics:
    """Metrics of the positive class ("bad"), unlike the macro averages of the main table."""
    y = fold.y_test
    return {
        "Acurácia": float(metrics.accuracy_score(y, predicted)),
        "Recall": float(metrics.recall_score(y, predicted)),
        "Especificidade": float(metrics.recall_score(y, predicted, pos_label=0)),
        "Precisão": float(metrics.precision_score(y, predicted, zero_division=0)),
        "F1-Score": float(metrics.f1_score(y, predicted)),
        "Acurácia treino": float(metrics.accuracy_score(fold.y_train, model.predict(fold.x_train))),
    }


def credit_folds() -> list[Fold]:
    dataset = load_arff(DATA_DIR / CREDIT_FILE)
    splitter = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=CREDIT_REPEATS, random_state=SEED)
    return make_folds(dataset, splitter.split(dataset.target, dataset.target))


def run_credit(folds: list[Fold]) -> list[Row]:
    def served(name: str) -> ModelFactory:
        return lambda encoder: build_credit_models(encoder.numeric_mask)[name]

    models: list[tuple[str, str, ModelFactory]] = [
        ("kNN (Euclidiana)", SCRATCH, served("knn")),
        ("kNN (Manhattan)", SCRATCH, lambda _: KNNClassifier(k=7, metric="manhattan")),
        ("Bayesiano (Univariado)", SCRATCH, served("bayes")),
        ("Perceptron", SCRATCH, served("perceptron")),
        ("kNN (Euclidiana)", SKLEARN, lambda _: KNeighborsClassifier(7)),
        ("kNN (Manhattan)", SKLEARN, lambda _: KNeighborsClassifier(7, metric="manhattan")),
        (
            "Bayes (GaussianNB + BernoulliNB)",
            SKLEARN,
            lambda encoder: SklearnMixedNaiveBayes(encoder, one_column_per_attribute=False),
        ),
        (
            "Bayes (GaussianNB + CategoricalNB)",
            SKLEARN,
            lambda encoder: SklearnMixedNaiveBayes(encoder, one_column_per_attribute=True),
        ),
        (
            "Perceptron",
            SKLEARN,
            lambda _: SkPerceptron(eta0=0.01, max_iter=100, tol=None, random_state=SEED),
        ),
        ("Classe majoritária", BASELINE, lambda _: DummyClassifier(strategy="most_frequent")),
    ]
    print(f"Credit: {FOLDS}-fold stratified CV, {CREDIT_REPEATS} repetitions", flush=True)
    return [
        {
            "modelo": name,
            "implementacao": implementation,
            **cross_validate(f"{name} [{implementation}]", factory, folds, score_credit),
        }
        for name, implementation, factory in models
    ]


def run_perceptron_sweep(folds: list[Fold]) -> list[Row]:
    print("Perceptron sweep", flush=True)
    rows = []
    for learning_rate in (0.001, 0.01, 0.1, 1.0):
        for epochs in (1, 5, 10, 25, 50, 100, 200):
            result = cross_validate(
                f"learning_rate={learning_rate} epochs={epochs}",
                lambda _, lr=learning_rate, n=epochs: Perceptron(lr, n, seed=SEED),  # type: ignore[misc]
                folds,
                score_perceptron,
            )
            rows.append({"taxa_aprendizado": learning_rate, "epocas": epochs, **result})
    return rows


# ---------------------------------------------------------------------------- wine


def _regression_metrics(target: FloatArray, predicted: FloatArray, n_features: int) -> Metrics:
    r2 = float(metrics.r2_score(target, predicted))
    mse = float(metrics.mean_squared_error(target, predicted))
    n = len(target)
    return {
        "R²": r2,
        "R² ajustado": 1 - (1 - r2) * (n - 1) / (n - n_features - 1),
        "MSE": mse,
        "RMSE": mse**0.5,
        "MAE": float(metrics.mean_absolute_error(target, predicted)),
    }


def score_wine(fold: Fold, _: Any, predicted: FloatArray) -> Metrics:
    return _regression_metrics(fold.y_test, predicted, fold.x_test.shape[1])


def score_wine_train_and_test(fold: Fold, model: Any, predicted: FloatArray) -> Metrics:
    n_features = fold.x_test.shape[1]
    on_test = _regression_metrics(fold.y_test, predicted, n_features)
    on_train = _regression_metrics(fold.y_train, model.predict(fold.x_train), n_features)
    return {
        **{f"{name} teste": value for name, value in on_test.items()},
        **{f"{name} treino": value for name, value in on_train.items()},
    }


def wine_folds() -> tuple[list[Fold], list[Fold]]:
    """Return folds that keep repeated rows together, and plain shuffled folds.

    1179 of the 6497 rows are exact copies of an earlier one. A plain k-fold puts copies on
    both sides of the split, so part of the test set was literally seen in training.
    """
    dataset = load_arff(DATA_DIR / WINE_FILE)
    seen: dict[tuple[float, ...], int] = {}
    groups = [seen.setdefault(tuple(map(float, row.values())), len(seen)) for row in dataset.rows]
    grouped = GroupKFold(FOLDS, shuffle=True, random_state=SEED)
    plain = KFold(FOLDS, shuffle=True, random_state=SEED)
    return (
        make_folds(dataset, grouped.split(groups, groups=groups)),
        make_folds(dataset, plain.split(groups)),
    )


def _sklearn_mlp(_: DatasetEncoder) -> Any:
    """The served MLP in scikit-learn terms (its loss is halved, so the rate doubles)."""
    return TransformedTargetRegressor(
        SkMLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="tanh",
            solver="sgd",
            learning_rate_init=0.02,
            momentum=0.0,
            alpha=0.0,
            batch_size=64,
            max_iter=200,
            n_iter_no_change=200,
            random_state=SEED,
        ),
        transformer=StandardScaler(),
    )


def run_wine(grouped: list[Fold], plain: list[Fold]) -> list[Row]:
    def served(name: str) -> ModelFactory:
        return lambda _: build_wine_models()[name]

    models: list[tuple[str, str, ModelFactory]] = [
        ("kNN (Euclidiana)", SCRATCH, lambda _: KNNRegressor(k=9, metric="euclidean")),
        ("kNN (Manhattan)", SCRATCH, served("knn")),
        ("Regressão Linear Múltipla", SCRATCH, served("linear_regression")),
        ("MLP (64-32 (Tanh))", SCRATCH, served("mlp")),
        ("kNN (Euclidiana)", SKLEARN, lambda _: KNeighborsRegressor(9)),
        ("kNN (Manhattan)", SKLEARN, lambda _: KNeighborsRegressor(9, metric="manhattan")),
        ("Regressão Linear Múltipla", SKLEARN, lambda _: SkLinearRegression()),
        ("MLP (64-32 (Tanh))", SKLEARN, _sklearn_mlp),
        ("Média do treino", BASELINE, lambda _: DummyRegressor()),
    ]
    rows = []
    print(f"Wine: {FOLDS}-fold CV, repeated rows kept in the same fold / plain", flush=True)
    for name, implementation, factory in models:
        label = f"{name} [{implementation}]"
        row = {
            "modelo": name,
            "implementacao": implementation,
            **cross_validate(label, factory, grouped, score_wine),
        }
        leaky = cross_validate(f"{label} plain", factory, plain, score_wine)
        for statistic in ("media", "desvio"):
            row[f"R² k-fold simples {statistic}"] = leaky[f"R² {statistic}"]
        rows.append(row)
    return rows


def run_mlp_sweep(folds: list[Fold]) -> list[Row]:
    print("MLP sweep", flush=True)
    configurations: list[tuple[str, dict[str, Any]]] = [
        ("16 (ReLU)", {"hidden_layers": (16,)}),
        ("32 (ReLU)", {"hidden_layers": (32,)}),
        ("64-32 (ReLU)", {}),
        ("128-64-32 (ReLU)", {"hidden_layers": (128, 64, 32)}),
        ("64-32 (Tanh)", {"activation": "tanh"}),
        ("64-32 (Sigmoide)", {"activation": "sigmoid"}),
        ("64-32 (lr=0.001)", {"learning_rate": 0.001}),
        ("64-32 (lr=0.05)", {"learning_rate": 0.05}),
        ("64-32 (400 épocas)", {"epochs": 400}),
    ]
    rows = []
    for name, overrides in configurations:
        options = {"hidden_layers": (64, 32), "seed": SEED, **overrides}
        model = MLPRegressor(**options)
        result = cross_validate(
            name,
            lambda _, options=options: MLPRegressor(**options),  # type: ignore[misc]
            folds,
            score_wine_train_and_test,
        )
        rows.append(
            {
                "topologia": name,
                "camadas": "-".join(map(str, model.hidden_layers)),
                "ativacao": model.activation,
                "taxa_aprendizado": model.learning_rate,
                "epocas": model.epochs,
                "parametros": model.parameter_count(folds[0].x_train.shape[1]),
                **result,
            }
        )
    return rows


# ---------------------------------------------------------------------------- output


def write_csv(path: Path, rows: list[Row]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.6f}" if "media" in k or "desvio" in k else v for k, v in row.items()}
            )


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def markdown_table(rows: list[dict[str, str]], columns: dict[str, str]) -> str:
    """Render ``mean ± std`` cells; ``columns`` maps CSV metric names to table headers."""
    lines = [
        "| Modelo | Implementação | " + " | ".join(columns.values()) + " |",
        "|---|---|" + "---:|" * len(columns),
    ]
    for row in rows:
        cells = [
            f"{float(row[f'{name} media']):.3f} ± {float(row[f'{name} desvio']):.3f}" for name in columns
        ]
        lines.append(f"| {row['modelo']} | {row['implementacao']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def credit_table() -> str:
    return markdown_table(
        read_csv(BENCHMARKS_DIR / "classificacao_credito.csv"),
        {
            "Acurácia": "Acurácia",
            "Recall": "Acurácia balanceada",
            "F1-Score": "F1 macro",
            "Recall mau pagador": "Recall de mau pagador",
        },
    )


def wine_table() -> str:
    return markdown_table(
        read_csv(BENCHMARKS_DIR / "regressao_vinho.csv"),
        {"R²": "R²", "RMSE": "RMSE", "MAE": "MAE", "R² k-fold simples": "R² (k-fold simples)"},
    )


def dot_plot(
    path: Path,
    title: str,
    labels: list[str],
    series: list[tuple[str, str, list[float], list[float]]],
    xlabel: str,
) -> None:
    """Horizontal dot plot of two series, with std whiskers and value labels."""
    fig, ax = plt.subplots(figsize=(8, 1.5 + 0.62 * len(labels)))
    positions = np.arange(len(labels))[::-1]
    for (name, color, means, stds), offset in zip(series, (0.16, -0.16), strict=True):
        ax.errorbar(
            means, positions + offset, xerr=stds, fmt="o", color=color, markersize=8,
            elinewidth=2, label=name,
        )  # fmt: skip
        for mean, std, y in zip(means, stds, positions + offset, strict=True):
            text = f"{round(mean, 2) + 0.0:.2f}"  # adding zero turns "-0.00" into "0.00"
            ax.annotate(
                text, (mean + std, y), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK,
            )  # fmt: skip
    ax.set_yticks(positions, labels, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.margins(x=0.1)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    ax.tick_params(axis="y", colors=INK)
    ax.spines[:].set_visible(False)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, color=INK)
    fig.legend(
        loc="upper left", bbox_to_anchor=(0.01, 1 - 0.3 / fig.get_figheight()), ncols=2,
        frameon=False, labelcolor=INK,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def write_main_figures(credit: list[Row], wine: list[Row]) -> None:
    def pick(rows: list[Row], metric: str) -> tuple[list[float], list[float]]:
        return [r[f"{metric} media"] for r in rows], [r[f"{metric} desvio"] for r in rows]

    credit = [row for row in credit if row["implementacao"] != SKLEARN]
    dot_plot(
        FIGURES_DIR / "classificacao_metricas.svg",
        "Crédito: a acurácia esconde o que a acurácia balanceada mostra",
        [row["modelo"] for row in credit],
        [
            ("Acurácia", BLUE, *pick(credit, "Acurácia")),
            ("Acurácia balanceada", ORANGE, *pick(credit, "Recall")),
        ],
        f"média ± desvio, {FOLDS} folds x {CREDIT_REPEATS} repetições",
    )
    wine = [row for row in wine if row["implementacao"] != SKLEARN]
    dot_plot(
        FIGURES_DIR / "regressao_r2.svg",
        "Vinho: linhas repetidas entre treino e teste inflam o R²",
        [row["modelo"] for row in wine],
        [
            ("Repetidas no mesmo fold", BLUE, *pick(wine, "R²")),
            ("K-fold simples", ORANGE, *pick(wine, "R² k-fold simples")),
        ],
        f"R² (média ± desvio em {FOLDS} folds)",
    )


def write_mlp_figure(rows: list[Row]) -> None:
    dot_plot(
        FIGURES_DIR / "regressao_mlp_arquiteturas.svg",
        "MLP: mais capacidade melhora o treino, não o teste",
        [row["topologia"] for row in rows],
        [
            (name, color, *([r[f"R² {split} {s}"] for r in rows] for s in ("media", "desvio")))  # type: ignore[misc]
            for name, color, split in (("Teste", BLUE, "teste"), ("Treino", ORANGE, "treino"))
        ],
        f"R² (média ± desvio em {FOLDS} folds)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--sweeps", action="store_true", help="also run the parameter sweeps")
    args = parser.parse_args()

    # NumPy on macOS Accelerate raises spurious flags in matmul; cross_validate checks that
    # every prediction is finite instead.
    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    # The number of epochs is fixed on purpose, to match the from-scratch MLP.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    matplotlib.rcParams["svg.hashsalt"] = "ml-from-scratch-api"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    credit = credit_folds()
    grouped, plain = wine_folds()
    credit_rows = run_credit(credit)
    wine_rows = run_wine(grouped, plain)
    write_csv(BENCHMARKS_DIR / "classificacao_credito.csv", credit_rows)
    write_csv(BENCHMARKS_DIR / "regressao_vinho.csv", wine_rows)
    write_main_figures(credit_rows, wine_rows)

    if args.sweeps:
        write_csv(BENCHMARKS_DIR / "classificacao_perceptron.csv", run_perceptron_sweep(credit))
        mlp_rows = run_mlp_sweep(grouped)
        write_csv(BENCHMARKS_DIR / "regressao_mlp_topologias.csv", mlp_rows)
        write_mlp_figure(mlp_rows)

    print(f"\n{credit_table()}\n\n{wine_table()}\n")
    print(f"Done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
