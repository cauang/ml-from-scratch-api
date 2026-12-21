from typing import get_args

import pytest
from fastapi.testclient import TestClient

from src.api.schemas import CreditPredictRequest, WinePredictRequest
from src.main import create_app
from src.ml.preprocessing import load_arff
from src.ml.trainer import CREDIT_FILE, DATA_DIR

CREDIT = "/api/v1/predict/credit"
WINE = "/api/v1/predict/wine"
JSON = {"Content-Type": "application/json"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    path = tmp_path_factory.mktemp("artifacts") / "model_bundle.pkl"
    with TestClient(create_app(artifacts_path=path, mlp_epochs=5)) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "credit_models": ["bayes", "knn", "perceptron"],
        "wine_models": ["knn", "linear_regression", "mlp"],
    }


def test_metrics_expose_every_benchmark(client):
    benchmarks = client.get("/api/v1/models/metrics").json()["benchmarks"]
    assert set(benchmarks) == {
        "credit_classification",
        "wine_regression",
        "perceptron_experiments",
        "mlp_topologies",
    }
    assert all(benchmarks.values())
    assert isinstance(benchmarks["credit_classification"][0]["Acurácia media"], float)


@pytest.mark.parametrize("model", ["knn", "bayes", "perceptron"])
def test_predict_credit(client, model):
    payload = {"model": model, "checking_status": "no checking", "duration": 12, "age": 38}
    response = client.post(CREDIT, json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["model_used"] == model
    assert body["prediction"] == ["good", "bad"][body["class_index"]]
    assert body["encoded_features"] == 61
    assert "credit_amount" in body["defaulted_fields"]
    assert not set(payload) & set(body["defaulted_fields"])


@pytest.mark.parametrize("model", ["mlp", "knn", "linear_regression"])
def test_predict_wine(client, model):
    payload = WinePredictRequest(model=model, alcohol=11.8).model_dump()
    response = client.post(WINE, json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["model_used"] == model
    assert 3.0 <= body["predicted_quality"] <= 9.0  # range of the training labels
    assert body["clamped_score_0_10"] == round(body["predicted_quality"], 2)
    assert body["defaulted_fields"] == []


def test_wine_score_is_clamped_outside_the_training_range(client):
    payload = {"model": "linear_regression", "volatile_acidity": 1000}
    body = client.post(WINE, json=payload).json()
    assert body["predicted_quality"] < 0
    assert body["clamped_score_0_10"] == 0.0


@pytest.mark.parametrize(
    ("url", "content", "field"),
    [
        (CREDIT, '{"checking_status": "banana"}', "checking_status"),
        (CREDIT, '{"model": "svm", "age": 30}', "model"),
        (CREDIT, '{"chekcing_status": "<0"}', "chekcing_status"),
        (CREDIT, '{"age": 17}', "age"),
        (WINE, '{"alcohol": "strong"}', "alcohol"),
        (WINE, '{"fixed_acidity": NaN}', "fixed_acidity"),
        (WINE, '{"fixed_acidity": Infinity}', "fixed_acidity"),
        (WINE, '{"model": "linear_regression", "fixed_acidity": 1e308}', "fixed_acidity"),
    ],
)
def test_invalid_fields_return_422(client, url, content, field):
    response = client.post(url, content=content, headers=JSON)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


@pytest.mark.parametrize("url", [CREDIT, WINE])
@pytest.mark.parametrize("content", ["", "{}", '{"model": "knn"}'])
def test_requests_without_any_feature_return_422(client, url, content):
    assert client.post(url, content=content, headers=JSON).status_code == 422


def test_schema_categories_match_the_dataset():
    dataset = load_arff(DATA_DIR / CREDIT_FILE)
    for name, is_categorical in dataset.categorical.items():
        field = CreditPredictRequest.model_fields[name]
        if is_categorical:
            assert set(get_args(field.annotation)) == {row[name] for row in dataset.rows}
        else:
            assert field.annotation is float
