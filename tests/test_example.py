"""Exemple de test unitaire."""
import os

import pytest


def test_project_files_exist():
    for f in ("model_pipeline.py", "main.py", "app.py"):
        assert os.path.exists(f)


def test_predict_missing_features():
    from model_pipeline import predict

    with pytest.raises(ValueError):
        predict(None, {})
