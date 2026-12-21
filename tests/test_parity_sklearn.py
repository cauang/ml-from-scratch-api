"""Correctness evidence: each model against scikit-learn on the project's own datasets."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import Perceptron as SkPerceptron
from sklearn.metrics import r2_score
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPRegressor as SkMLPRegressor

from src.ml.models import (
    KNNClassifier,
    KNNRegressor,
    LinearRegression,
    MixedNaiveBayes,
    MLPRegressor,
    Perceptron,
    pairwise_distances,
)


def _assert_knn_parity(model, reference, x_test):
    """Compare distances everywhere and predictions wherever the neighbour set is unique.

    If the k-th and (k+1)-th neighbours are equally distant, either is a valid choice and
    the two libraries may pick different rows, so those queries are left out. The share
    assertion makes sure that nearly every query is still compared.
    """
    k = model.k
    expected_distances, _ = reference.kneighbors(x_test, n_neighbors=k + 1)
    distances = pairwise_distances(x_test, model.train_features, model.metric)
    nearest = np.sort(distances, axis=1)[:, : k + 1]
    # The dot-product form of the euclidean distance has an absolute error of ~1e-7 near zero.
    np.testing.assert_allclose(nearest, expected_distances, rtol=0, atol=1e-6)

    unambiguous = expected_distances[:, k] - expected_distances[:, k - 1] > 1e-6
    assert unambiguous.mean() > 0.95
    np.testing.assert_allclose(
        model.predict(x_test)[unambiguous],
        reference.predict(x_test)[unambiguous],
        rtol=1e-12,
    )


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("k", [1, 7])
def test_knn_classifier_matches_sklearn(credit, metric, k):
    _assert_knn_parity(
        KNNClassifier(k=k, metric=metric).fit(credit.x_train, credit.y_train),
        KNeighborsClassifier(k, metric=metric).fit(credit.x_train, credit.y_train),
        credit.x_test,
    )


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("k", [1, 9])
def test_knn_regressor_matches_sklearn(wine, metric, k):
    # The dataset repeats many rows, and each repetition is an exact distance tie.
    x_train, first = np.unique(wine.x_train, axis=0, return_index=True)
    y_train = wine.y_train[first]
    _assert_knn_parity(
        KNNRegressor(k=k, metric=metric).fit(x_train, y_train),
        KNeighborsRegressor(k, metric=metric).fit(x_train, y_train),
        wine.x_test,
    )


def test_linear_regression_matches_sklearn(wine):
    ours = LinearRegression().fit(wine.x_train, wine.y_train)
    reference = SkLinearRegression().fit(wine.x_train, wine.y_train)
    np.testing.assert_allclose(ours.coefficients[0], reference.intercept_, rtol=1e-10)
    np.testing.assert_allclose(ours.coefficients[1:], reference.coef_, rtol=1e-9)


@pytest.mark.parametrize("noise", [1e-5, 1e-7, 0.0])
def test_linear_regression_survives_collinear_columns(noise):
    """Regression test: the normal equations were off by up to 0.04 on this data."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    x = np.column_stack([x, x[:, 0] + noise * rng.normal(size=200)])
    y = x @ np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(LinearRegression().fit(x, y).predict(x), y, atol=1e-8)


def test_naive_bayes_matches_gaussian_plus_bernoulli(credit):
    """Same joint log-likelihood as GaussianNB + BernoulliNB, counting the prior once."""
    numeric = credit.numeric_mask
    ours = MixedNaiveBayes(binary_columns=~numeric, variance_floor=0.0)
    ours.fit(credit.x_train, credit.y_train)

    gaussian = GaussianNB(var_smoothing=0.0).fit(credit.x_train[:, numeric], credit.y_train)
    bernoulli = BernoulliNB(alpha=1.0).fit(credit.x_train[:, ~numeric], credit.y_train)
    expected = (
        gaussian.predict_joint_log_proba(credit.x_test[:, numeric])
        + bernoulli.predict_joint_log_proba(credit.x_test[:, ~numeric])
        - np.log(gaussian.class_prior_)
    )
    np.testing.assert_allclose(ours.joint_log_likelihood(credit.x_test), expected, rtol=1e-9)
    np.testing.assert_array_equal(ours.predict(credit.x_test), expected.argmax(axis=1))


def test_perceptron_reaches_the_same_weights_as_sklearn(credit):
    """From zero weights and in the same order, both follow the same trajectory.

    On a score of exactly zero this project predicts class 1 while scikit-learn always
    updates. With zero weights that only happens on the first sample, and starting with a
    class 0 row makes both rules agree there.
    """
    first = int(np.flatnonzero(credit.y_train == 0)[0])
    order = np.r_[first, np.delete(np.arange(len(credit.y_train)), first)]
    x, y = credit.x_train[order], credit.y_train[order]

    ours = Perceptron(learning_rate=0.1, epochs=20, init="zeros", shuffle=False).fit(x, y)
    reference = SkPerceptron(eta0=0.1, max_iter=20, tol=None, shuffle=False).fit(x, y)
    np.testing.assert_allclose(ours.weights, reference.coef_[0], atol=1e-9)
    np.testing.assert_allclose(ours.bias, reference.intercept_[0], atol=1e-9)


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid"])
def test_mlp_follows_sklearn_step_by_step(wine, activation):
    """Full-batch gradient descent from the same weights must give the same network.

    scikit-learn minimises ``squared_error / 2 + alpha / (2n) * w**2`` and this project
    minimises ``squared_error + l2 / 2 * w**2``, hence the conversion of the two
    hyperparameters below.
    """
    x, y = wine.x_train[:300], wine.y_train[:300]
    y = (y - y.mean()) / y.std()
    learning_rate, l2, momentum, epochs = 0.01, 0.1, 0.9, 50

    ours = MLPRegressor(
        hidden_layers=(8, 5),
        activation=activation,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=len(x),
        normalize_target=False,
        momentum=momentum,
        l2=l2,
    )
    reference = SkMLPRegressor(
        hidden_layer_sizes=(8, 5),
        activation="logistic" if activation == "sigmoid" else activation,
        solver="sgd",
        learning_rate_init=2 * learning_rate,
        alpha=l2 * len(x) / 2,
        batch_size=len(x),
        momentum=momentum,
        nesterovs_momentum=False,
        shuffle=False,
    )
    # The first call only allocates the network; then start over from our initial weights.
    reference.partial_fit(x, y)
    ours._init_parameters(x.shape[1])
    reference.coefs_ = [w.copy() for w in ours.weights]
    reference.intercepts_ = [b.copy() for b in ours.biases]
    del reference._optimizer
    for _ in range(epochs):
        reference.partial_fit(x, y)

    ours.fit(x, y)
    for weights, expected in zip(ours.weights, reference.coefs_, strict=True):
        np.testing.assert_allclose(weights, expected, atol=1e-10)
    np.testing.assert_allclose(ours.predict(wine.x_test), reference.predict(wine.x_test), atol=1e-9)


def test_mlp_quality_is_comparable_to_sklearn(wine):
    """Independent initialisation and shuffling: only the resulting quality can be compared."""
    ours = MLPRegressor((16,), activation="tanh", epochs=30).fit(wine.x_train, wine.y_train)
    mean, std = wine.y_train.mean(), wine.y_train.std()
    reference = SkMLPRegressor(
        hidden_layer_sizes=(16,),
        activation="tanh",
        solver="sgd",
        learning_rate_init=0.02,
        momentum=0.0,
        alpha=0.0,
        batch_size=64,
        max_iter=30,
        tol=0.0,
        n_iter_no_change=30,
        random_state=42,
    ).fit(wine.x_train, (wine.y_train - mean) / std)

    ours_r2 = r2_score(wine.y_test, ours.predict(wine.x_test))
    reference_r2 = r2_score(wine.y_test, reference.predict(wine.x_test) * std + mean)
    assert ours_r2 > 0.25
    assert abs(ours_r2 - reference_r2) < 0.03
