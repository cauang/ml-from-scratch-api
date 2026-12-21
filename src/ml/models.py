"""Classical models and a small neural network written directly on top of NumPy.

Every estimator follows the same contract: ``fit(features, target)`` returns the
estimator and ``predict(features)`` returns a one-dimensional array.
"""

import math
import random
from typing import Literal, Self

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

Metric = Literal["euclidean", "manhattan"]
Activation = Literal["relu", "tanh", "sigmoid", "linear"]


def pairwise_distances(samples: FloatArray, base: FloatArray, metric: Metric) -> FloatArray:
    """Return the ``len(samples) x len(base)`` matrix of distances."""
    if metric == "euclidean":
        squared = (
            (samples**2).sum(axis=1)[:, None] + (base**2).sum(axis=1)[None, :] - 2 * samples @ base.T
        )
        return np.sqrt(np.maximum(squared, 0.0))
    if metric == "manhattan":
        return np.array([np.abs(base - sample).sum(axis=1) for sample in samples])
    raise ValueError(f"unknown metric: {metric}")


class _KNN:
    train_features: FloatArray

    def __init__(self, k: int = 5, metric: Metric = "euclidean") -> None:
        self.k = k
        self.metric = metric

    def _neighbors(self, features: FloatArray) -> IntArray:
        distances = pairwise_distances(features, self.train_features, self.metric)
        # A stable sort makes distance ties deterministic: the earliest training row wins.
        return np.argsort(distances, axis=1, kind="stable")[:, : self.k]


class KNNClassifier(_KNN):
    """Majority vote among the k nearest neighbours; vote ties go to the smallest class."""

    def fit(self, features: FloatArray, target: npt.NDArray) -> Self:
        self.train_features = features
        self.train_target = target.astype(int)
        self.classes = np.unique(self.train_target)
        return self

    def predict(self, features: FloatArray) -> IntArray:
        labels = self.train_target[self._neighbors(features)]
        votes = np.stack([(labels == label).sum(axis=1) for label in self.classes], axis=1)
        return self.classes[votes.argmax(axis=1)]


class KNNRegressor(_KNN):
    """Unweighted mean of the k nearest neighbours."""

    def fit(self, features: FloatArray, target: FloatArray) -> Self:
        self.train_features = features
        self.train_target = target
        return self

    def predict(self, features: FloatArray) -> FloatArray:
        return self.train_target[self._neighbors(features)].mean(axis=1)


class MixedNaiveBayes:
    """Naive Bayes with one univariate model per column and class.

    Continuous columns use a Gaussian. Columns flagged in ``binary_columns`` (one-hot
    encoded categories) use a Bernoulli with Laplace smoothing, which makes the model
    equivalent to combining scikit-learn's ``GaussianNB`` and ``BernoulliNB(alpha=1)``.
    """

    def __init__(self, binary_columns: BoolArray | None = None, variance_floor: float = 1e-9) -> None:
        self.binary_columns = binary_columns
        self.variance_floor = variance_floor

    def fit(self, features: FloatArray, target: npt.NDArray) -> Self:
        target = target.astype(int)
        self._binary = (
            np.zeros(features.shape[1], dtype=bool)
            if self.binary_columns is None
            else self.binary_columns
        )
        self.classes = np.unique(target)
        self.log_priors = np.log([np.mean(target == label) for label in self.classes])

        per_class = [features[target == label] for label in self.classes]
        continuous = [rows[:, ~self._binary] for rows in per_class]
        binary = [rows[:, self._binary] for rows in per_class]
        self.means = np.array([rows.mean(axis=0) for rows in continuous])
        self.variances = np.array([rows.var(axis=0) for rows in continuous]) + self.variance_floor
        self.frequencies = np.array([(rows.sum(axis=0) + 1) / (len(rows) + 2) for rows in binary])
        return self

    def joint_log_likelihood(self, features: FloatArray) -> FloatArray:
        """Return ``log P(class) + log P(row | class)``, one column per class."""
        continuous = features[:, ~self._binary]
        binary = features[:, self._binary]
        scores = []
        for i in range(len(self.classes)):
            gaussian = -0.5 * (
                np.log(2 * np.pi * self.variances[i])
                + (continuous - self.means[i]) ** 2 / self.variances[i]
            )
            frequency = self.frequencies[i]
            bernoulli = binary * np.log(frequency) + (1 - binary) * np.log(1 - frequency)
            scores.append(self.log_priors[i] + gaussian.sum(axis=1) + bernoulli.sum(axis=1))
        return np.stack(scores, axis=1)

    def predict(self, features: FloatArray) -> IntArray:
        return self.classes[self.joint_log_likelihood(features).argmax(axis=1)]


class LinearRegression:
    """Ordinary least squares solved with the Moore-Penrose pseudo-inverse.

    The pseudo-inverse is taken from the design matrix itself. Going through the normal
    equations (``pinv(X.T @ X) @ X.T @ y``) would square the condition number and lose
    precision when columns are almost collinear.
    """

    @staticmethod
    def _with_intercept(features: FloatArray) -> FloatArray:
        return np.hstack([np.ones((len(features), 1)), features])

    def fit(self, features: FloatArray, target: FloatArray) -> Self:
        design = self._with_intercept(features)
        cutoff = max(design.shape) * np.finfo(float).eps
        self.coefficients = np.linalg.pinv(design, rcond=cutoff) @ target
        return self

    def predict(self, features: FloatArray) -> FloatArray:
        return self._with_intercept(features) @ self.coefficients


class MLPRegressor:
    """Multi-layer perceptron for regression, trained by mini-batch backpropagation.

    The output layer is linear with a single unit. The target is standardised internally
    during training and mapped back to its original scale in ``predict``. The objective
    minimised for each batch is ``mean((output - target)**2) + l2 / 2 * sum(weights**2)``.
    """

    def __init__(
        self,
        hidden_layers: tuple[int, ...] = (64,),
        activation: Activation = "relu",
        learning_rate: float = 0.01,
        epochs: int = 200,
        batch_size: int = 64,
        seed: int = 42,
        normalize_target: bool = True,
        momentum: float = 0.0,
        l2: float = 0.0,
    ) -> None:
        self.hidden_layers = tuple(hidden_layers)
        self.activation = activation
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.normalize_target = normalize_target
        self.momentum = momentum
        self.l2 = l2
        self.loss_history: list[float] = []

    def _activate(self, z: FloatArray) -> FloatArray:
        if self.activation == "relu":
            return np.maximum(z, 0.0)
        if self.activation == "tanh":
            return np.tanh(z)
        if self.activation == "sigmoid":
            # Overflow-safe form of the logistic function.
            return 0.5 * (1.0 + np.tanh(0.5 * z))
        if self.activation == "linear":
            return z
        raise ValueError(f"unknown activation: {self.activation}")

    def _activation_derivative(self, z: FloatArray, activated: FloatArray) -> FloatArray:
        if self.activation == "relu":
            return (z > 0).astype(float)
        if self.activation == "tanh":
            return 1.0 - activated**2
        if self.activation == "sigmoid":
            return activated * (1.0 - activated)
        if self.activation == "linear":
            return np.ones_like(z)
        raise ValueError(f"unknown activation: {self.activation}")

    def _layer_shapes(self, n_inputs: int) -> list[tuple[int, int]]:
        sizes = [n_inputs, *self.hidden_layers, 1]
        return list(zip(sizes[:-1], sizes[1:], strict=False))

    def _init_parameters(self, n_inputs: int) -> None:
        rng = random.Random(self.seed)
        self.weights: list[FloatArray] = []
        self.biases: list[FloatArray] = []
        for fan_in, fan_out in self._layer_shapes(n_inputs):
            if self.activation == "relu":
                std = math.sqrt(2.0 / fan_in)  # He
            else:
                std = math.sqrt(2.0 / (fan_in + fan_out))  # Xavier
            self.weights.append(
                np.array([[rng.gauss(0.0, std) for _ in range(fan_out)] for _ in range(fan_in)])
            )
            self.biases.append(np.zeros(fan_out))

    def _forward(self, features: FloatArray) -> tuple[list[FloatArray], list[FloatArray]]:
        """Return the activations of every layer (input included) and the pre-activations."""
        activations = [features]
        pre_activations = []
        last_layer = len(self.weights) - 1
        for layer, (weights, biases) in enumerate(zip(self.weights, self.biases, strict=False)):
            z = activations[-1] @ weights + biases
            pre_activations.append(z)
            activations.append(z if layer == last_layer else self._activate(z))
        return activations, pre_activations

    def _gradients(
        self, features: FloatArray, target: FloatArray
    ) -> tuple[list[FloatArray], list[FloatArray], float]:
        """Backpropagate one batch.

        Returns the gradients of the objective for weights and biases, plus the sum of
        squared errors of the batch (without the L2 term).
        """
        activations, pre_activations = self._forward(features)
        error = activations[-1].ravel() - target
        delta = (2.0 / len(features)) * error.reshape(-1, 1)

        weight_gradients: list[FloatArray] = []
        bias_gradients: list[FloatArray] = []
        for layer in range(len(self.weights) - 1, -1, -1):
            weight_gradients.append(activations[layer].T @ delta + self.l2 * self.weights[layer])
            bias_gradients.append(delta.sum(axis=0))
            if layer > 0:
                delta = (delta @ self.weights[layer].T) * self._activation_derivative(
                    pre_activations[layer - 1], activations[layer]
                )
        return weight_gradients[::-1], bias_gradients[::-1], float(error @ error)

    def fit(self, features: FloatArray, target: FloatArray) -> Self:
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=np.float64)
        self._init_parameters(features.shape[1])

        if self.normalize_target:
            self.target_mean = float(target.mean())
            self.target_std = float(target.std()) or 1.0
        else:
            self.target_mean, self.target_std = 0.0, 1.0
        scaled_target = np.asarray((target - self.target_mean) / self.target_std, dtype=np.float64)

        n_samples = len(features)
        rng = random.Random(self.seed + 1)
        order = list(range(n_samples))
        parameters = [*self.weights, *self.biases]
        velocities = [np.zeros_like(parameter) for parameter in parameters]
        self.loss_history = []

        for _ in range(self.epochs):
            rng.shuffle(order)
            squared_error = 0.0
            for start in range(0, n_samples, self.batch_size):
                batch = order[start : start + self.batch_size]
                weight_gradients, bias_gradients, batch_error = self._gradients(
                    features[batch], scaled_target[batch]
                )
                squared_error += batch_error
                for parameter, velocity, gradient in zip(
                    parameters, velocities, [*weight_gradients, *bias_gradients], strict=False
                ):
                    velocity *= self.momentum
                    velocity -= self.learning_rate * gradient
                    parameter += velocity
            # Running mean over the epoch, reported in squared units of the original target.
            self.loss_history.append(squared_error / n_samples * self.target_std**2)
        return self

    def predict(self, features: FloatArray) -> FloatArray:
        activations, _ = self._forward(np.asarray(features, dtype=float))
        return activations[-1].ravel() * self.target_std + self.target_mean

    def parameter_count(self, n_inputs: int) -> int:
        return sum(fan_in * fan_out + fan_out for fan_in, fan_out in self._layer_shapes(n_inputs))


class Perceptron:
    """Rosenblatt's perceptron for binary targets (0/1), trained online.

    For each sample ``output = step(w . x + b)``; on a mistake
    ``w += learning_rate * (y - output) * x`` and ``b += learning_rate * (y - output)``.
    Samples are reshuffled every epoch with a fixed seed.

    Starting from zero, the learning rate only rescales the weights and never changes a
    prediction. The default is therefore a small random initialisation, which makes the
    learning rate affect the trajectory.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        epochs: int = 100,
        init: Literal["random", "zeros"] = "random",
        seed: int = 42,
        shuffle: bool = True,
    ) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.init = init
        self.seed = seed
        self.shuffle = shuffle
        self.errors_per_epoch: list[int] = []

    def fit(self, features: FloatArray, target: npt.NDArray) -> Self:
        features = np.asarray(features, dtype=float)
        target = np.asarray(target).astype(int)
        n_samples, n_features = features.shape
        rng = random.Random(self.seed)

        self.weights: FloatArray
        if self.init == "zeros":
            self.weights = np.zeros(n_features)
            self.bias = 0.0
        else:
            self.weights = np.array([rng.gauss(0.0, 0.01) for _ in range(n_features)])
            self.bias = rng.gauss(0.0, 0.01)

        order = list(range(n_samples))
        self.errors_per_epoch = []
        for _ in range(self.epochs):
            if self.shuffle:
                rng.shuffle(order)
            errors = 0
            for i in order:
                output = 1 if features[i] @ self.weights + self.bias >= 0 else 0
                if output != target[i]:
                    step = self.learning_rate * (target[i] - output)
                    self.weights += step * features[i]
                    self.bias += step
                    errors += 1
            self.errors_per_epoch.append(errors)
        return self

    def predict(self, features: FloatArray) -> IntArray:
        scores = np.asarray(features, dtype=float) @ self.weights + self.bias
        return np.where(scores >= 0, 1, 0)
