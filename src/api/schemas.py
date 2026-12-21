from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

# Generous ceiling for physical measurements: it only exists to reject values that would
# overflow the models. Anything outside the training range is still an extrapolation.
Measurement = Annotated[float, Field(ge=0, le=10_000)]


class PredictRequest(BaseModel):
    """Omitted features fall back to fixed defaults, but at least one must be sent."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @property
    def defaulted_fields(self) -> list[str]:
        return [
            name
            for name in type(self).model_fields
            if name != "model" and name not in self.model_fields_set
        ]

    @model_validator(mode="after")
    def _require_a_feature(self) -> Self:
        if not self.model_fields_set - {"model"}:
            raise PydanticCustomError("no_features", "Informe ao menos um atributo além de 'model'.")
        return self


class CreditPredictRequest(PredictRequest):
    model: Literal["knn", "bayes", "perceptron"] = Field(
        default="bayes",
        description="Modelo de classificação implementado do zero em NumPy",
    )
    checking_status: Literal["<0", "0<=X<200", ">=200", "no checking"] = "<0"
    duration: float = Field(default=12.0, gt=0, le=1200, description="Prazo do crédito em meses")
    credit_history: Literal[
        "all paid",
        "critical/other existing credit",
        "delayed previously",
        "existing paid",
        "no credits/all paid",
    ] = "existing paid"
    purpose: Literal[
        "business",
        "domestic appliance",
        "education",
        "furniture/equipment",
        "new car",
        "other",
        "radio/tv",
        "repairs",
        "retraining",
        "used car",
    ] = "radio/tv"
    credit_amount: float = Field(default=2500.0, gt=0, le=1e9)
    savings_status: Literal["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"] = "<100"
    employment: Literal["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"] = "1<=X<4"
    installment_commitment: float = Field(default=3.0, ge=1, le=4)
    personal_status: Literal["female div/dep/mar", "male div/sep", "male mar/wid", "male single"] = (
        "male single"
    )
    other_parties: Literal["none", "co applicant", "guarantor"] = "none"
    residence_since: float = Field(default=2.0, ge=1, le=4)
    property_magnitude: Literal["real estate", "life insurance", "car", "no known property"] = (
        "real estate"
    )
    age: float = Field(default=32.0, ge=18, le=100)
    other_payment_plans: Literal["none", "bank", "stores"] = "none"
    housing: Literal["own", "rent", "for free"] = "own"
    existing_credits: float = Field(default=1.0, ge=1, le=100)
    job: Literal[
        "unemp/unskilled non res",
        "unskilled resident",
        "skilled",
        "high qualif/self emp/mgmt",
    ] = "skilled"
    num_dependents: float = Field(default=1.0, ge=1, le=100)
    own_telephone: Literal["none", "yes"] = "yes"
    foreign_worker: Literal["yes", "no"] = "yes"


class CreditPredictResponse(BaseModel):
    model_used: str
    prediction: Literal["good", "bad"]
    class_index: int
    encoded_features: int
    defaulted_fields: list[str] = Field(
        description="Atributos ausentes na requisição, preenchidos com o valor padrão"
    )


class WinePredictRequest(PredictRequest):
    model: Literal["mlp", "knn", "linear_regression"] = Field(
        default="mlp",
        description="Modelo de regressão implementado do zero em NumPy",
    )
    fixed_acidity: Measurement = 7.4
    volatile_acidity: Measurement = 0.35
    citric_acid: Measurement = 0.32
    residual_sugar: Measurement = 2.4
    chlorides: Measurement = 0.075
    free_sulfur_dioxide: Measurement = 18.0
    total_sulfur_dioxide: Measurement = 60.0
    density: float = Field(default=0.996, gt=0, le=10_000)
    pH: float = Field(default=3.28, ge=0, le=14)
    sulphates: Measurement = 0.62
    alcohol: float = Field(default=11.2, gt=0, le=100, description="Teor alcoólico em % vol.")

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
    defaulted_fields: list[str] = Field(
        description="Atributos ausentes na requisição, preenchidos com o valor padrão"
    )


class HealthResponse(BaseModel):
    status: str
    credit_models: list[str]
    wine_models: list[str]


class MetricsResponse(BaseModel):
    benchmarks: dict[str, list[dict[str, Any]]]
