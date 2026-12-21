from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from src.api.routes import router
from src.ml.trainer import (
    ARTIFACTS_PATH,
    BENCHMARKS_DIR,
    DATA_DIR,
    MLP_EPOCHS,
    load_benchmarks,
    load_or_train_bundle,
)


def create_app(
    artifacts_path: Path = ARTIFACTS_PATH,
    data_dir: Path = DATA_DIR,
    benchmarks_dir: Path = BENCHMARKS_DIR,
    mlp_epochs: int = MLP_EPOCHS,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle = load_or_train_bundle(
            artifacts_path=artifacts_path,
            data_dir=data_dir,
            mlp_epochs=mlp_epochs,
        )
        app.state.benchmarks = load_benchmarks(benchmarks_dir=benchmarks_dir)
        yield

    app = FastAPI(
        title="ML From Scratch API",
        version="1.0.0",
        description=(
            "API REST em FastAPI expondo modelos de Machine Learning e Redes Neurais "
            "(kNN, Bayesiano, Perceptron, Regressao Linear e MLP) implementados do zero em NumPy."
        ),
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
