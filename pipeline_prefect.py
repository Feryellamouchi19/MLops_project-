"""Pipeline Prefect - Atelier 3 + 4 (UP ASI - MLOps).

Usage :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow api
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # pas de fenetre graphique

from prefect import flow, get_run_logger, task  # noqa: E402

# On ne cible que nos fichiers (sinon scan de tout l'environnement)
PROJECT_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
]
REPO_URL = "https://github.com/Feryellamouchi19/MLops_project-.git"
REPO_BRANCH = "main"
CHEMIN_CSV = "diabetic_data.csv"
CHEMIN_MODELE = "modele_xgboost_surveillance.pkl"

TEST_TEMPLATE = '''"""Exemple de test unitaire."""
import os

import pytest


def test_project_files_exist():
    for f in ("model_pipeline.py", "main.py", "app.py"):
        assert os.path.exists(f)


def test_predict_missing_features():
    from model_pipeline import predict

    with pytest.raises(ValueError):
        predict(None, {})
'''


def _run(cmd):
    """Execute une commande, logge la sortie, leve une erreur si echec."""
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
    _run(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=100",
            "--extend-ignore=E203,W503",
            *PROJECT_FILES,
        ]
    )


@task(name="Securite du code")
def check_security():
    # -ll : on ne bloque que sur les alertes de severite moyenne ou haute
    _run([sys.executable, "-m", "bandit", "-q", "-ll", *PROJECT_FILES])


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
    from model_pipeline import prepare_data

    return prepare_data(CHEMIN_CSV)  # X_train, X_test, y_train, y_test


@task(name="Entrainement du modele")
def train_model_task(X_train, y_train):
    from model_pipeline import train_model

    return train_model(X_train, y_train)  # modele, X_val, y_val


@task(name="Sauvegarder le modele")
def save_model_task(modele):
    from model_pipeline import SEUIL_FINAL, save_model

    save_model(modele, SEUIL_FINAL, CHEMIN_MODELE)
    return CHEMIN_MODELE


@task(name="Charger le modele")
def load_model_task():
    from model_pipeline import load_model

    return load_model(CHEMIN_MODELE)  # modele, seuil


@task(name="Evaluer le modele")
def evaluate_model_task(modele, X_test, y_test, seuil):
    from model_pipeline import evaluate_model

    return evaluate_model(modele, X_test, y_test, seuil)


@task(name="Lancer l'API FastAPI")
def start_api(host="127.0.0.1", port=8000):
    logger = get_run_logger()
    logger.info(
        "API disponible sur http://%s:%s/docs (Ctrl+C pour arreter)", host, port
    )
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                host,
                "--port",
                str(port),
            ],
            check=True,
        )
    except KeyboardInterrupt:
        logger.info("API arretee")


@task(name="Lancer MLflow UI")
def start_mlflow_ui(host="127.0.0.1", port=5000):
    logger = get_run_logger()
    logger.info("MLflow UI sur http://127.0.0.1:%s (Ctrl+C pour arreter)", port)
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mlflow",
                "ui",
                "--backend-store-uri",
                "sqlite:///mlflow.db",
                "--host",
                host,
                "--port",
                str(port),
            ],
            check=True,
        )
    except KeyboardInterrupt:
        logger.info("MLflow UI arretee")


@task(name="Recuperer le projet")
def fetch_project(repo_url=REPO_URL, branch=REPO_BRANCH):
    """Met a jour le projet depuis git (clone s'il n'existe pas encore)."""
    logger = get_run_logger()
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}  # jamais de saisie interactive

    if Path(".git").exists():
        cmd = ["git", "pull", "--ff-only", "origin", branch]
    else:
        cmd = ["git", "clone", "--branch", branch, repo_url, "projet_git"]
        logger.info("Pas de depot local : clonage dans ./projet_git")

    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    logger.info(result.stdout or "(aucune sortie)")
    if result.returncode != 0:
        # Non bloquant : on continue avec la version locale du projet
        logger.warning(
            "Recuperation impossible, version locale utilisee : %s", result.stderr
        )
        return False
    return True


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
    X_train, X_test, y_train, y_test = prepare_data_task()
    modele, _, _ = train_model_task(X_train, y_train)
    save_model_task(modele)


@flow(name="evaluate")
def evaluate_flow():
    _, X_test, _, y_test = prepare_data_task()
    modele, seuil = load_model_task()
    return evaluate_model_task(modele, X_test, y_test, seuil)


@flow(name="fetch")
def fetch_flow():
    fetch_project()


@flow(name="all")
def all_flow():
    fetch_project()  # 1ere etape : recuperer le projet
    code_flow()  # etapes code avant la preparation des donnees
    X_train, X_test, y_train, y_test = prepare_data_task()
    modele, _, _ = train_model_task(X_train, y_train)
    save_model_task(modele)
    _, seuil = load_model_task()
    return evaluate_model_task(modele, X_test, y_test, seuil)


@flow(name="api")
def api_flow():
    start_api()


@flow(name="mlflow")
def mlflow_flow():
    start_mlflow_ui()


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
    "api": api_flow,
    "fetch": fetch_flow,
    "mlflow": mlflow_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
