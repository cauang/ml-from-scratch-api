from fastapi import APIRouter, Request

from src.api.schemas import (
    CreditPredictRequest,
    CreditPredictResponse,
    HealthResponse,
    MetricsResponse,
    WinePredictRequest,
    WinePredictResponse,
)
from src.ml.artifacts import ModelBundle

router = APIRouter()


def _get_bundle(request: Request) -> ModelBundle:
    bundle: ModelBundle = request.app.state.bundle
    return bundle


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health(request: Request) -> HealthResponse:
    bundle = _get_bundle(request)
    return HealthResponse(
        status="ok",
        credit_models=sorted(bundle.credit_models.keys()),
        wine_models=sorted(bundle.wine_models.keys()),
    )


@router.get("/api/v1/models/metrics", response_model=MetricsResponse, tags=["Benchmarks"])
def model_metrics(request: Request) -> MetricsResponse:
    return MetricsResponse(benchmarks=request.app.state.benchmarks)


@router.post(
    "/api/v1/predict/credit",
    response_model=CreditPredictResponse,
    tags=["Inference"],
)
def predict_credit(payload: CreditPredictRequest, request: Request) -> CreditPredictResponse:
    bundle = _get_bundle(request)
    features = payload.model_dump(exclude={"model"})
    vec = bundle.credit_encoder.transform([features])
    model = bundle.credit_models[payload.model]
    class_idx = int(model.predict(vec)[0])
    return CreditPredictResponse(
        model_used=payload.model,
        prediction=bundle.credit_labels[class_idx],
        class_index=class_idx,
        encoded_features=int(vec.shape[1]),
        defaulted_fields=payload.defaulted_fields,
    )


@router.post(
    "/api/v1/predict/wine",
    response_model=WinePredictResponse,
    tags=["Inference"],
)
def predict_wine(payload: WinePredictRequest, request: Request) -> WinePredictResponse:
    bundle = _get_bundle(request)
    vec = bundle.wine_encoder.transform([payload.to_arff_dict()])
    model = bundle.wine_models[payload.model]
    score = float(model.predict(vec)[0])
    clamped = max(0.0, min(10.0, score))
    return WinePredictResponse(
        model_used=payload.model,
        predicted_quality=round(score, 4),
        clamped_score_0_10=round(clamped, 2),
        defaulted_fields=payload.defaulted_fields,
    )
