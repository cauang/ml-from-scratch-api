import pickle
import subprocess
import sys

import pytest

from src.ml import trainer
from src.ml.artifacts import load_bundle, save_bundle, training_fingerprint
from src.ml.trainer import DATA_DIR, MLP_EPOCHS, ROOT_DIR, load_or_train_bundle


@pytest.fixture(scope="module")
def bundle():
    return trainer.train_models(mlp_epochs=1)


def test_bundle_round_trip(tmp_path, bundle):
    path = tmp_path / "nested" / "bundle.pkl"
    save_bundle(bundle, path, "abc")
    restored = load_bundle(path, "abc")
    assert restored is not None
    assert restored.credit_models.keys() == bundle.credit_models.keys()
    assert [p.name for p in path.parent.iterdir()] == ["bundle.pkl"]  # no temporary file left


def test_unusable_bundles_are_ignored(tmp_path, bundle):
    path = tmp_path / "bundle.pkl"
    assert load_bundle(path, "abc") is None  # missing

    save_bundle(bundle, path, "other")
    assert load_bundle(path, "abc") is None  # outdated

    path.write_bytes(path.read_bytes()[:100])
    assert load_bundle(path, "abc") is None  # truncated

    path.write_bytes(b"csrc.ml.modelos\nKNNClassificador\n.")
    assert load_bundle(path, "abc") is None  # class that no longer exists

    path.write_bytes(pickle.dumps(["old format"]))
    assert load_bundle(path, "abc") is None


def test_outdated_bundle_is_retrained_and_replaced(tmp_path):
    path = tmp_path / "bundle.pkl"
    path.write_bytes(b"not a pickle")
    load_or_train_bundle(path, mlp_epochs=1)
    assert load_bundle(path, training_fingerprint(DATA_DIR, 1)) is not None
    assert load_bundle(path, training_fingerprint(DATA_DIR, 2)) is None


def test_service_still_works_when_the_bundle_cannot_be_written(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    bundle = load_or_train_bundle(blocker / "bundle.pkl", mlp_epochs=1)
    assert set(bundle.wine_models) == {"mlp", "knn", "linear_regression"}


def test_bundle_written_by_the_command_line_can_be_loaded(tmp_path):
    """Regression test: running the trainer as __main__ used to produce an unloadable pickle."""
    path = tmp_path / "bundle.pkl"
    subprocess.run(
        [sys.executable, "-m", "src.ml.trainer", "--output", str(path)], cwd=ROOT_DIR, check=True
    )
    assert load_bundle(path, training_fingerprint(DATA_DIR, MLP_EPOCHS)) is not None
