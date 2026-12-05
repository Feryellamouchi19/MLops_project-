"""Ajoute le suivi MLflow dans model_pipeline.py (Atelier 5)."""

import shutil
from pathlib import Path

FICHIER = Path("model_pipeline.py")
src = FICHIER.read_text(encoding="utf-8")

if "init_mlflow" in src:
    raise SystemExit("MLflow est deja integre dans model_pipeline.py")


def remplacer(texte, ancre, nouveau):
    if texte.count(ancre) != 1:
        raise SystemExit(f"Ancre introuvable ou ambigue :\n{ancre}")
    return texte.replace(ancre, nouveau)


# 1. Imports
src = remplacer(
    src,
    "import joblib\nimport warnings\n",
    "import joblib\nimport mlflow\nimport mlflow.sklearn\nimport warnings\n"
    "from pathlib import Path\n",
)

# 2. Configuration MLflow
src = remplacer(
    src,
    "SEUIL_FINAL = 0.500\n",
    '''SEUIL_FINAL = 0.500

# Configuration MLflow (meme base SQLite que `mlflow ui`)
MLFLOW_TRACKING_URI = "sqlite:///" + str(
    Path(__file__).resolve().parent / "mlflow.db"
)
MLFLOW_EXPERIMENT = "surveillance_diabetes"


def init_mlflow():
    """Configure l'URI de suivi et l'experience MLflow."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
''',
)

# 3. Entrainement : hyperparametres, metriques, modele
src = remplacer(
    src,
    "    return meilleur_xgb, X_val, y_val\n",
    '''    # --- Suivi MLflow ---
    init_mlflow()
    with mlflow.start_run(run_name="training", nested=True):
        mlflow.log_param("n_iter", n_iter)
        mlflow.log_param("seuil_optimal", round(float(seuil_optimal), 4))
        for nom, valeur in random_search_xgb.best_params_.items():
            mlflow.log_param(nom.replace("classification__", ""), valeur)
        mlflow.log_metric("f1_cv", float(random_search_xgb.best_score_))
        mlflow.log_metric("f1_validation", float(f1_val[indice]))
        mlflow.sklearn.log_model(sk_model=meilleur_xgb, name="modele_xgboost")

    return meilleur_xgb, X_val, y_val
''',
)

# 4. Evaluation : metriques
src = remplacer(
    src,
    '    return {\n        "accuracy": accuracy_score(y_test, y_pred_final),\n',
    '''    # --- Suivi MLflow ---
    init_mlflow()
    with mlflow.start_run(run_name="evaluation", nested=True):
        mlflow.log_param("seuil_decision", seuil_final)
        mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred_final))
        mlflow.log_metric(
            "precision", precision_score(y_test, y_pred_final, zero_division=0)
        )
        mlflow.log_metric(
            "recall", recall_score(y_test, y_pred_final, zero_division=0)
        )
        mlflow.log_metric("f1", f1_score(y_test, y_pred_final, zero_division=0))
        mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_proba_test))

    return {
        "accuracy": accuracy_score(y_test, y_pred_final),
''',
)

# 5. Sauvegarde : artefact
src = remplacer(
    src,
    "        artefact,\n        chemin\n    )\n",
    '''        artefact,
        chemin
    )

    # --- Suivi MLflow : fichier du modele comme artefact ---
    init_mlflow()
    with mlflow.start_run(run_name="save_model", nested=True):
        mlflow.log_param("chemin_modele", chemin)
        mlflow.log_artifact(chemin)
''',
)

shutil.copy(FICHIER, "model_pipeline_avant_mlflow.py")
FICHIER.write_text(src, encoding="utf-8")
print("OK : model_pipeline.py modifie (sauvegarde : model_pipeline_avant_mlflow.py)")
