from pathlib import Path

from fastapi.testclient import TestClient

from src.main import create_app


def _build_client(tmp_path: Path) -> TestClient:
    app = create_app(artifacts_path=tmp_path / "model_bundle.pkl", mlp_epochs=15)
    return TestClient(app)


def test_health_and_benchmarks(tmp_path: Path):
    with _build_client(tmp_path) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert set(body["credit_models"]) == {"bayes", "knn", "perceptron"}
        assert set(body["wine_models"]) == {"knn", "linear_regression", "mlp"}

        metrics = client.get("/api/v1/models/metrics")
        assert metrics.status_code == 200
        benchmarks = metrics.json()["benchmarks"]
        assert len(benchmarks["credit_classification"]) >= 3
        assert len(benchmarks["wine_regression"]) >= 4


def test_predict_credit_all_models(tmp_path: Path):
    with _build_client(tmp_path) as client:
        for model_name in ("knn", "bayes", "perceptron"):
            resp = client.post(
                "/api/v1/predict/credit",
                json={
                    "model": model_name,
                    "checking_status": "no checking",
                    "duration": 12,
                    "credit_amount": 1800,
                    "age": 38,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["model_used"] == model_name
            assert data["prediction"] in {"good", "bad"}
            assert data["encoded_features"] > 20


def test_predict_wine_all_models(tmp_path: Path):
    with _build_client(tmp_path) as client:
        for model_name in ("mlp", "knn", "linear_regression"):
            resp = client.post(
                "/api/v1/predict/wine",
                json={
                    "model": model_name,
                    "fixed_acidity": 7.3,
                    "volatile_acidity": 0.30,
                    "citric_acid": 0.35,
                    "residual_sugar": 2.0,
                    "chlorides": 0.065,
                    "free_sulfur_dioxide": 20.0,
                    "total_sulfur_dioxide": 55.0,
                    "density": 0.995,
                    "pH": 3.30,
                    "sulphates": 0.68,
                    "alcohol": 11.8,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["model_used"] == model_name
            assert 0.0 <= data["clamped_score_0_10"] <= 10.0
