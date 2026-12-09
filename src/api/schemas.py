from typing import Any, Literal

from pydantic import BaseModel, Field


class CreditPredictRequest(BaseModel):
    model: Literal["knn", "bayes", "perceptron"] = Field(
        default="bayes",
        description="Modelo de classificacao implementado do zero em NumPy",
    )
    checking_status: str = Field(default="<0", examples=["<0", "0<=X<200", "no checking"])
    duration: float = Field(default=12.0, gt=0, description="Prazo do credito em meses")
    credit_history: str = Field(default="existing paid")
    purpose: str = Field(default="radio/tv")
    credit_amount: float = Field(default=2500.0, gt=0)
    savings_status: str = Field(default="<100")
    employment: str = Field(default="1<=X<4")
    installment_commitment: float = Field(default=3.0, ge=1, le=4)
    personal_status: str = Field(default="male single")
    other_parties: str = Field(default="none")
    residence_since: float = Field(default=2.0, ge=1, le=4)
    property_magnitude: str = Field(default="real estate")
    age: float = Field(default=32.0, ge=18, le=100)
    other_payment_plans: str = Field(default="none")
    housing: str = Field(default="own")
    existing_credits: float = Field(default=1.0, ge=1)
    job: str = Field(default="skilled")
    num_dependents: float = Field(default=1.0, ge=1)
    own_telephone: str = Field(default="yes")
    foreign_worker: str = Field(default="yes")


class CreditPredictResponse(BaseModel):
    model_used: str
    prediction: Literal["good", "bad"]
    class_index: int
    encoded_features: int


class WinePredictRequest(BaseModel):
    model: Literal["mlp", "knn", "linear_regression"] = Field(
        default="mlp",
        description="Modelo de regressao implementado do zero em NumPy",
    )
    fixed_acidity: float = Field(default=7.4, ge=0)
    volatile_acidity: float = Field(default=0.35, ge=0)
    citric_acid: float = Field(default=0.32, ge=0)
    residual_sugar: float = Field(default=2.4, ge=0)
    chlorides: float = Field(default=0.075, ge=0)
    free_sulfur_dioxide: float = Field(default=18.0, ge=0)
    total_sulfur_dioxide: float = Field(default=60.0, ge=0)
    density: float = Field(default=0.996, gt=0)
    pH: float = Field(default=3.28, ge=0, le=14)
    sulphates: float = Field(default=0.62, ge=0)
    alcohol: float = Field(default=11.2, gt=0)

    def to_arff_dict(self) -> dict[str, float]:
        return {
            "fixed.acidity": self.fixed_acidity,
            "volatile.acidity": self.volatile_acidity,
            "citric.acid": self.citric_acid,
            "residual.sugar": self.residual_sugar,
            "chlorides": self.chlorides,
            "free.sulfur.dioxide": self.free_sulfur_dioxide,
            "total.sulfur.dioxide": self.total_sulfur_dioxide,
            "density": self.density,
            "pH": self.pH,
            "sulphates": self.sulphates,
            "alcohol": self.alcohol,
        }


class WinePredictResponse(BaseModel):
    model_used: str
    predicted_quality: float
    clamped_score_0_10: float


class HealthResponse(BaseModel):
    status: str
    credit_models: list[str]
    wine_models: list[str]


class MetricsResponse(BaseModel):
    benchmarks: dict[str, list[dict[str, Any]]]
