import numpy as np
import pytest

from src.ml.models import (
    KNNClassifier,
    KNNRegressor,
    LinearRegression,
    MixedNaiveBayes,
    MLPRegressor,
    Perceptron,
    pairwise_distances,
)


@pytest.mark.parametrize(
    "model",
    [
        KNNClassifier(k=1),
        KNNClassifier(k=1, metric="manhattan"),
        MixedNaiveBayes(),
        Perceptron(learning_rate=0.1, epochs=50),
    ],
)
def test_classifiers_separate_two_clusters(model):
    x_train = np.array([[0.0, 0.0], [0.2, 0.1], [5.0, 5.0], [5.2, 4.9]])
    y_train = np.array([0, 0, 1, 1])
    model.fit(x_train, y_train)
    assert list(model.predict(np.array([[0.1, 0.0], [5.1, 5.1]]))) == [0, 1]


def test_regressors_learn_a_linear_relationship():
    x_train = np.linspace(0.0, 10.0, 40).reshape(-1, 1)
    y_train = 2.0 * x_train.ravel() + 1.0
    x_test = np.array([[2.0], [8.0]])

    linear = LinearRegression().fit(x_train, y_train)
    np.testing.assert_allclose(linear.predict(x_test), [5.0, 17.0], atol=1e-10)

    knn = KNNRegressor(k=3).fit(x_train, y_train)
    np.testing.assert_allclose(knn.predict(x_test), [5.0, 17.0], atol=1.0)

    mlp = MLPRegressor(
        hidden_layers=(16,), activation="tanh", learning_rate=0.05, epochs=120, batch_size=16
    ).fit(x_train, y_train)
    np.testing.assert_allclose(mlp.predict(x_test), [5.0, 17.0], atol=1.5)
    assert len(mlp.loss_history) == 120
    assert mlp.loss_history[-1] < 0.05 * mlp.loss_history[0]


def test_pairwise_distances_known_values():
    samples, base = np.array([[0.0, 0.0]]), np.array([[3.0, 4.0], [0.0, 0.0]])
    np.testing.assert_allclose(pairwise_distances(samples, base, "euclidean"), [[5.0, 0.0]])
    np.testing.assert_allclose(pairwise_distances(samples, base, "manhattan"), [[7.0, 0.0]])


def test_knn_distance_ties_are_resolved_by_training_order():
    x_train = np.array([[1.0], [-1.0], [1.0], [-1.0]])
    model = KNNRegressor(k=1).fit(x_train, np.array([10.0, 20.0, 30.0, 40.0]))
    assert model.predict(np.array([[0.0]])) == [10.0]


def test_naive_bayes_can_be_refitted_with_another_number_of_columns():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 10)
    model = MixedNaiveBayes().fit(rng.normal(size=(20, 2)), y)
    model.fit(rng.normal(size=(20, 5)), y)
    assert model.predict(rng.normal(size=(3, 5))).shape == (3,)


def test_perceptron_converges_on_separable_data():
    """Novikoff's theorem: with a positive margin the number of mistakes is finite."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(400, 2))
    margin = x @ np.array([2.0, -1.0]) + 0.3
    x, y = x[np.abs(margin) > 0.1], (margin[np.abs(margin) > 0.1] > 0).astype(int)

    model = Perceptron(learning_rate=0.1, epochs=200).fit(x, y)
    assert model.errors_per_epoch[0] > 0
    assert model.errors_per_epoch[-1] == 0
    np.testing.assert_array_equal(model.predict(x), y)


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid", "linear"])
def test_backpropagation_matches_numerical_gradient(activation):
    """Central differences over every parameter of a two-hidden-layer network."""
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(12, 4)), rng.normal(size=12)
    model = MLPRegressor(hidden_layers=(6, 5), activation=activation, l2=0.05)
    model._init_parameters(x.shape[1])

    def objective() -> float:
        activations, _ = model._forward(x)
        penalty = 0.5 * model.l2 * sum(float((w**2).sum()) for w in model.weights)
        return float(np.mean((activations[-1].ravel() - y) ** 2)) + penalty

    weight_gradients, bias_gradients, _ = model._gradients(x, y)
    step = 1e-6
    for parameters, gradients in (
        (model.weights, weight_gradients),
        (model.biases, bias_gradients),
    ):
        for parameter, gradient in zip(parameters, gradients, strict=True):
            numerical = np.zeros_like(parameter)
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + step
                above = objective()
                parameter[index] = original - step
                below = objective()
                parameter[index] = original
                numerical[index] = (above - below) / (2 * step)
            np.testing.assert_allclose(gradient, numerical, rtol=1e-6, atol=1e-8)


def test_mlp_training_is_reproducible_and_seed_dependent():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(80, 3)), rng.normal(size=80)
    first, second, other = (
        MLPRegressor((8,), epochs=5, seed=seed).fit(x, y).predict(x) for seed in (1, 1, 2)
    )
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    assert not np.allclose(first, other)


def test_mlp_parameter_count():
    assert MLPRegressor(hidden_layers=(64, 32)).parameter_count(11) == 2881


def test_unknown_options_are_rejected():
    x, y = np.zeros((2, 1)), np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="unknown metric"):
        KNNRegressor(k=1, metric="cosine").fit(x, y).predict(x)
    with pytest.raises(ValueError, match="unknown activation"):
        MLPRegressor(activation="gelu").fit(x, y)
