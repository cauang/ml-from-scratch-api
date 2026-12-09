import numpy as np

from src.ml.modelos import (
    BayesUnivariado,
    KNNClassificador,
    KNNRegressor,
    MLPRegressor,
    Perceptron,
    RegressaoLinearMultipla,
)


def test_classification_models_fit_and_predict_linearly_separable_data():
    x_train = np.array([[0.0, 0.0], [0.2, 0.1], [5.0, 5.0], [5.2, 4.9]])
    y_train = np.array([0, 0, 1, 1])
    x_test = np.array([[0.1, 0.0], [5.1, 5.1]])

    for model in (
        KNNClassificador(k=1),
        BayesUnivariado(),
        Perceptron(taxa_aprendizado=0.1, epocas=50, semente=42),
    ):
        model.fit(x_train, y_train)
        preds = model.predict(x_test)
        assert list(preds) == [0, 1]


def test_regression_models_learn_linear_relationship():
    x_train = np.linspace(0.0, 10.0, 40).reshape(-1, 1)
    y_train = 2.0 * x_train.ravel() + 1.0
    x_test = np.array([[2.0], [8.0]])

    lin = RegressaoLinearMultipla().fit(x_train, y_train)
    assert np.allclose(lin.predict(x_test), [5.0, 17.0], atol=1e-4)

    knn = KNNRegressor(k=3).fit(x_train, y_train)
    assert np.allclose(knn.predict(x_test), [5.0, 17.0], atol=1.0)

    mlp = MLPRegressor(
        camadas_ocultas=(16,),
        ativacao="tanh",
        taxa_aprendizado=0.05,
        epocas=120,
        tamanho_lote=16,
        semente=42,
    ).fit(x_train, y_train)
    assert np.allclose(mlp.predict(x_test), [5.0, 17.0], atol=1.5)
    assert len(mlp.historico_perda) == 120
