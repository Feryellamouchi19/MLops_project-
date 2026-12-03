"""Pipeline Prefect - Atelier 3 (UP ASI - MLOps).

Usage :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
"""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

# Etape 04 : on ne cible que nos fichiers (sinon scan de tout l'environnement)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
MODEL_PATH = "model.joblib"

TEST_TEMPLATE = '''"""Exemple de test unitaire."""
import os


def test_project_files_exist():
    for f in ("model_pipeline.py", "main.py", "pipeline_prefect.py"):
        assert os.path.exists(f)


def test_model_pipeline_importable():
    import model_pipeline  # noqa: F401
'''


def _run(cmd):
    """Execute une commande shell, logge la sortie et leve une erreur si echec."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        logger.info(result.stdout)
    if result.returncode != 0:
        logger.error(result.stderr or result.stdout)
        raise RuntimeError(f"Echec ({result.returncode}) : {' '.join(cmd)}")


# ---------------------------------------------------------------- TASKS
@task(name="Installer les dependances")
def install_dependencies():
    _run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code")
def format_code():
    _run([sys.executable, "-m", "black", *PROJECT_FILES])


@task(name="Qualite du code")
def check_quality():
    _run([sys.executable, "-m", "flake8", "--max-line-length=100", *PROJECT_FILES])


@task(name="Securite du code")
def check_security():
    _run([sys.executable, "-m", "bandit", "-q", *PROJECT_FILES])


@task(name="Tests unitaires")
def run_unit_tests():
    tests_dir = Path("tests")
    tests_dir.mkdir(exist_ok=True)
    test_file = tests_dir / "test_example.py"
    if not test_file.exists():
        test_file.write_text(TEST_TEMPLATE)
    _run([sys.executable, "-m", "pytest", "tests", "-q"])


@task(name="Preparation des donnees")
def prepare_data_task():
    from model_pipeline import prepare_data  # adapter au nom reel

    return prepare_data()


@task(name="Entrainement du modele")
def train_model_task(data):
    from model_pipeline import train_model  # adapter au nom reel

    return train_model(data)


@task(name="Sauvegarder le modele")
def save_model_task(model):
    from model_pipeline import save_model  # adapter au nom reel

    save_model(model, MODEL_PATH)
    return MODEL_PATH


@task(name="Charger le modele")
def load_model_task():
    from model_pipeline import load_model  # adapter au nom reel

    return load_model(MODEL_PATH)


@task(name="Evaluer le modele")
def evaluate_model_task(model, data):
    from model_pipeline import evaluate_model  # adapter au nom reel

    return evaluate_model(model, data)


# ---------------------------------------------------------------- FLOWS
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    data = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, data)


@flow(name="all")
def all_flow():
    # Etapes code avant la preparation des donnees (etape 04)
    code_flow()
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)
    return evaluate_model_task(model, data)


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,  # alias utilise dans l'enonce
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
