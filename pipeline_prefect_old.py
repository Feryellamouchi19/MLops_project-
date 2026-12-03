
import subprocess
import sys
import joblib
import argparse

from prefect import task, flow

from main import CHEMIN_CSV, CHEMIN_MODELE
from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    evaluate_model
)


# 1. Installation des dependances
@task
def install_dependencies():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True
    )


# 2. Preparation des donnees
@task
def prepare_data_task():
    return prepare_data(CHEMIN_CSV)


# 3. Entrainement du modele
@task
def train_model_task(X_train, y_train):
    model, X_val, y_val = train_model(X_train, y_train)
    return model


# 4. Sauvegarde du modele
@task
def save_model_task(model):
    save_model(model, chemin=CHEMIN_MODELE)


# 5. Chargement du modele
@task
def load_model_task():
    artefact = joblib.load(CHEMIN_MODELE)
    return artefact["modele"]


# 6. Evaluation du modele
@task
def evaluate_model_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


# FLOW 1 : ALL
@flow(name="all")
def all():
    install_dependencies()

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = train_model_task(X_train, y_train)

    save_model_task(model)

    loaded_model = load_model_task()

    evaluate_model_task(loaded_model, X_test, y_test)


# FLOW 2 : TRAIN
@flow(name="train")
def train():
    X_train, X_test, y_train, y_test = prepare_data_task()

    model = train_model_task(X_train, y_train)

    save_model_task(model)


# FLOW 3 : EVALUATE
@flow(name="evaluate")
def evaluate():
    X_train, X_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    evaluate_model_task(model, X_test, y_test)


# Execution des flows
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        choices=["all", "entrainement", "evaluate"],
        default="all"
    )

    args = parser.parse_args()

    if args.flow == "all":
        all()

    elif args.flow == "entrainement":
        train()

    elif args.flow == "evaluate":
        evaluate()
