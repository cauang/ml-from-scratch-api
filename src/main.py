import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.routes import router
from src.ml.trainer import (
    ARTIFACTS_PATH,
    BENCHMARKS_DIR,
    DATA_DIR,
    MLP_EPOCHS,
    load_benchmarks,
    load_or_train_bundle,
)


async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Default FastAPI 422 body, but safe for payloads that contain NaN or Infinity.

    Python's JSON parser accepts those tokens and the error echoes the input back, which
    strict JSON cannot represent: without this the client would get a 500.
    """
    errors = json.dumps(jsonable_encoder(exc.errors()))
    return JSONResponse({"detail": json.loads(errors, parse_constant=str)}, status_code=422)


def create_app(
    artifacts_path: Path = ARTIFACTS_PATH,
    data_dir: Path = DATA_DIR,
    benchmarks_dir: Path = BENCHMARKS_DIR,
    mlp_epochs: int = MLP_EPOCHS,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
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
            "(kNN, Bayesiano, Perceptron, Regressão Linear e MLP) implementados do zero em NumPy."
        ),
        lifespan=lifespan,
    )
    app.add_exception_handler(RequestValidationError, _validation_error)  # type: ignore[arg-type]
    app.include_router(router)
    return app


app = create_app()
