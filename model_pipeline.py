import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    precision_recall_curve,
)

import joblib
import mlflow
import mlflow.sklearn
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


# Variables finales retenues après la sélection de variables
# (intersection Matrice d'association / Forward Selection / Lasso)
FEATURES_FINALES = [
    "admission_source_id",
    "diabetesMed",
    "diag_1",
    "diag_2",
    "diag_3",
    "glimepiride",
    "glipizide",
    "insulin",
    "metformin",
    "number_emergency",
    "number_outpatient",
    "pioglitazone",
    "time_in_hospital",
]

# Seuil de décision retenu dans le notebook
SEUIL_FINAL = 0.500

# Configuration MLflow (meme base SQLite que `mlflow ui`)
MLFLOW_TRACKING_URI = "sqlite:///" + str(Path(__file__).resolve().parent / "mlflow.db")
MLFLOW_EXPERIMENT = "surveillance_diabetes"


def init_mlflow():
    """Configure l'URI de suivi et l'experience MLflow."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


# ============================================================
# 1. PREPARATION DES DONNEES
# ============================================================
def prepare_data(chemin_csv="diabetic_data.csv"):
    """
    Charge et prétraite les données.

    Étapes (identiques au notebook) :
      - lecture du CSV
      - remplacement de "?" par NaN
      - suppression des colonnes ayant plus de 40 % de valeurs manquantes
      - remplissage des variables catégorielles manquantes par "Unknown"
      - suppression de payer_code et des colonnes constantes
      - création du score et de la cible Besoin_Surveillance
      - séparation X / y puis train / test (80 / 20, stratifié)
      - sélection des variables finales

    Retourne : X_train_final, X_test_final, y_train, y_test
    """
    # --- Chargement ---
    df = pd.read_csv(chemin_csv)
    df = df.copy()

    # --- Valeurs manquantes ---
    df = df.replace("?", np.nan)

    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df)) * 100

    missing_table = pd.DataFrame(
        {
            "Variable": df.columns,
            "Valeurs_manquantes": missing_count.values,
            "Pourcentage": missing_percent.values,
        }
    )

    missing_table = missing_table[missing_table["Valeurs_manquantes"] > 0].sort_values(
        by="Pourcentage", ascending=False
    )

    threshold = 40

    cols_to_drop = missing_table[missing_table["Pourcentage"] > threshold][
        "Variable"
    ].tolist()

    print("Colonnes supprimées :")
    print(cols_to_drop)

    df = df.drop(columns=cols_to_drop)
    print("Nouvelle dimension :", df.shape)

    categorical_missing = ["race", "diag_1", "diag_2", "diag_3"]

    for col in categorical_missing:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    df = df.drop(columns=["payer_code"], errors="ignore")

    print("Nombre total de valeurs manquantes :", df.isnull().sum().sum())

    # --- Colonnes constantes ---
    unique_counts = df.nunique().sort_values()
    constant_cols = unique_counts[unique_counts == 1]

    print("Colonnes constantes :")
    print(constant_cols)

    df = df.drop(columns=constant_cols.index)
    print("Nouvelle dimension :", df.shape)

    # --- Création de la variable cible ---
    variables_score = [
        "num_procedures",
        "num_medications",
        "num_lab_procedures",
        "number_diagnoses",
    ]

    scaler = StandardScaler()

    df_score = df[variables_score].copy()

    df_score_standardise = pd.DataFrame(
        scaler.fit_transform(df_score), columns=variables_score, index=df.index
    )

    df["score_surveillance"] = df_score_standardise.mean(axis=1)

    seuil = df["score_surveillance"].quantile(0.75)

    df["Besoin_Surveillance"] = (df["score_surveillance"] >= seuil).astype(int)

    print("Seuil de surveillance :", seuil)
    print("\nRépartition de la variable cible :")
    print(df["Besoin_Surveillance"].value_counts())

    # --- Séparation X / y ---
    colonnes_a_exclure = [
        "encounter_id",
        "patient_nbr",
        "num_procedures",
        "num_medications",
        "num_lab_procedures",
        "number_diagnoses",
        "score_surveillance",
        "Besoin_Surveillance",
        "readmitted",
    ]

    X = df.drop(columns=colonnes_a_exclure, errors="ignore")
    y = df["Besoin_Surveillance"]

    print("Dimensions de X :", X.shape)
    print("Dimensions de y :", y.shape)

    # --- Train / Test ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("X_train :", X_train.shape)
    print("X_test :", X_test.shape)

    # --- Sélection finale des variables ---
    X_train = X_train.drop(columns=colonnes_a_exclure, errors="ignore")
    X_test = X_test.drop(columns=colonnes_a_exclure, errors="ignore")

    features_finales = [
        col
        for col in FEATURES_FINALES
        if col in X_train.columns and col in X_test.columns
    ]

    X_train_final = X_train[features_finales].copy()
    X_test_final = X_test[features_finales].copy()

    print("Nombre de variables finales :", len(features_finales))
    print("X_train_final :", X_train_final.shape)
    print("X_test_final  :", X_test_final.shape)

    return X_train_final, X_test_final, y_train, y_test


# ============================================================
# 2. ENTRAINEMENT DU MODELE
# ============================================================
def train_model(X_train_final, y_train, n_iter=60):
    """
    Entraîne le modèle XGBoost optimisé (RandomizedSearchCV).

    Étapes (identiques au notebook) :
      - séparation entraînement / validation (80 / 20)
      - équilibrage de la partie entraînement uniquement (sample)
      - pipeline : prétraitement + XGBClassifier
      - recherche aléatoire des hyperparamètres (scoring = f1)
      - calcul du seuil optimal sur la validation non équilibrée

    Retourne : meilleur_xgb, X_val, y_val
    """
    # 1. Séparer les données d'entraînement et de validation
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train_final, y_train, test_size=0.20, random_state=42, stratify=y_train
    )

    # 2. Équilibrer UNIQUEMENT la partie d'entraînement
    train_data = X_fit.copy()
    train_data["Besoin_Surveillance"] = np.asarray(y_fit)

    classe_0 = train_data[train_data["Besoin_Surveillance"] == 0]
    classe_1 = train_data[train_data["Besoin_Surveillance"] == 1]

    classe_0_sample = classe_0.sample(n=len(classe_1), random_state=42)

    train_equilibre = pd.concat([classe_0_sample, classe_1]).sample(
        frac=1, random_state=42
    )

    X_fit_eq = train_equilibre.drop(columns=["Besoin_Surveillance"])
    y_fit_eq = train_equilibre["Besoin_Surveillance"]

    # 3. Identification des variables et prétraitement
    variables_numeriques = X_fit_eq.select_dtypes(include="number").columns.tolist()

    variables_categorielles = X_fit_eq.select_dtypes(exclude="number").columns.tolist()

    preprocesseur = ColumnTransformer(
        [
            (
                "numerique",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                variables_numeriques,
            ),
            (
                "categorielle",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                variables_categorielles,
            ),
        ]
    )

    # 4. Créer le pipeline
    pipeline_xgb = Pipeline(
        [
            ("pretraitement", preprocesseur),
            (
                "classification",
                XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1),
            ),
        ]
    )

    # 5. Espace de recherche des hyperparamètres
    parametres = {
        "classification__n_estimators": [200, 300, 400, 500, 600],
        "classification__max_depth": [2, 3, 4, 5, 6, 8],
        "classification__learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2],
        "classification__subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "classification__colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "classification__min_child_weight": [1, 3, 5, 7, 10],
        "classification__gamma": [0, 0.1, 0.3, 0.5, 1, 2],
        "classification__reg_alpha": [0, 0.01, 0.1, 1],
        "classification__reg_lambda": [1, 2, 5, 10],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    random_search_xgb = RandomizedSearchCV(
        estimator=pipeline_xgb,
        param_distributions=parametres,
        n_iter=n_iter,
        scoring="f1",
        cv=cv,
        verbose=2,
        random_state=42,
        n_jobs=-1,
        refit=True,
    )

    # 6. Recherche des meilleurs paramètres
    random_search_xgb.fit(X_fit_eq, y_fit_eq)

    print("Meilleurs paramètres :")
    print(random_search_xgb.best_params_)

    print("\nF1-score moyen en validation croisée :")
    print(round(random_search_xgb.best_score_, 4))

    meilleur_xgb = random_search_xgb.best_estimator_

    # 7. Seuil optimal sur la validation non équilibrée
    proba_val = meilleur_xgb.predict_proba(X_val)[:, 1]

    precisions, recalls, seuils = precision_recall_curve(y_val, proba_val)

    f1_val = (
        2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-10)
    )

    indice = np.argmax(f1_val)
    seuil_optimal = seuils[indice]

    print("\nSeuil optimal sur la validation :", round(seuil_optimal, 4))
    print("F1-score de validation au seuil choisi :", round(f1_val[indice], 4))

    # --- Suivi MLflow ---
    init_mlflow()
    with mlflow.start_run(run_name="training", nested=True):
        mlflow.log_param("n_iter", n_iter)
        mlflow.log_param("seuil_optimal", round(float(seuil_optimal), 4))
        for nom, valeur in random_search_xgb.best_params_.items():
            mlflow.log_param(nom.replace("classification__", ""), valeur)
        mlflow.log_metric("f1_cv", float(random_search_xgb.best_score_))
        mlflow.log_metric("f1_validation", float(f1_val[indice]))
        mlflow.sklearn.log_model(
            sk_model=meilleur_xgb,
            name="modele_xgboost",
            serialization_format="cloudpickle",
        )

    return meilleur_xgb, X_val, y_val


# ============================================================
# 3. EVALUATION DU MODELE
# ============================================================
def evaluate_model(modele, X_test_final, y_test, seuil_final=SEUIL_FINAL):
    """
    Évalue le modèle sur le jeu de test original.

    Affiche : Accuracy, Précision, Recall, F1-score, ROC-AUC,
    rapport de classification et matrice de confusion.

    Retourne : dictionnaire des métriques
    """
    y_proba_test = modele.predict_proba(X_test_final)[:, 1]
    y_pred_final = (y_proba_test >= seuil_final).astype(int)

    print("\n===== XGBOOST OPTIMISÉ =====")
    print("Accuracy :", round(accuracy_score(y_test, y_pred_final), 4))
    print(
        "Précision :", round(precision_score(y_test, y_pred_final, zero_division=0), 4)
    )
    print("Recall :", round(recall_score(y_test, y_pred_final, zero_division=0), 4))
    print("F1-score :", round(f1_score(y_test, y_pred_final, zero_division=0), 4))
    print("ROC-AUC :", round(roc_auc_score(y_test, y_proba_test), 4))

    print("\nRapport de classification :")
    print(
        classification_report(
            y_test,
            y_pred_final,
            target_names=["Surveillance normale", "Surveillance accrue"],
            zero_division=0,
        )
    )

    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred_final))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred_final,
        display_labels=["Surveillance normale", "Surveillance accrue"],
        cmap="Blues",
        xticks_rotation=15,
    )

    plt.title("XGBoost optimisé - seuil ajusté")
    plt.tight_layout()
    plt.show()

    # --- Suivi MLflow ---
    init_mlflow()
    with mlflow.start_run(run_name="evaluation", nested=True):
        mlflow.log_param("seuil_decision", seuil_final)
        mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred_final))
        mlflow.log_metric(
            "precision", precision_score(y_test, y_pred_final, zero_division=0)
        )
        mlflow.log_metric("recall", recall_score(y_test, y_pred_final, zero_division=0))
        mlflow.log_metric("f1", f1_score(y_test, y_pred_final, zero_division=0))
        mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_proba_test))

    return {
        "accuracy": accuracy_score(y_test, y_pred_final),
        "precision": precision_score(y_test, y_pred_final, zero_division=0),
        "recall": recall_score(y_test, y_pred_final, zero_division=0),
        "f1": f1_score(y_test, y_pred_final, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba_test),
    }


# ============================================================
# 4. SAUVEGARDE DU MODELE
# ============================================================
def save_model(modele, seuil=SEUIL_FINAL, chemin="modele_xgboost_surveillance.pkl"):
    """
    Sauvegarde le modèle entraîné et son seuil de décision.
    """
    artefact = {"modele": modele, "seuil": seuil}

    joblib.dump(artefact, chemin)

    # --- Suivi MLflow : fichier du modele comme artefact ---
    init_mlflow()
    with mlflow.start_run(run_name="save_model", nested=True):
        mlflow.log_param("chemin_modele", chemin)
        mlflow.log_artifact(chemin)

    print("Modèle et seuil enregistrés avec succès !")


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================
if __name__ == "__main__":
    X_train_final, X_test_final, y_train, y_test = prepare_data("diabetic_data.csv")

    meilleur_xgb, X_val, y_val = train_model(X_train_final, y_train)

    evaluate_model(meilleur_xgb, X_test_final, y_test)

    save_model(meilleur_xgb)


# ============================================================
# 5. CHARGEMENT ET PREDICTION
# ============================================================
def load_model(chemin="modele_xgboost_surveillance.pkl"):
    """Charge le modèle et son seuil depuis le disque."""
    artefact = joblib.load(chemin)
    return artefact["modele"], artefact["seuil"]


def predict(modele, features, seuil=SEUIL_FINAL):
    """
    Prédit le besoin de surveillance d'un patient.

    features : dictionnaire {nom_variable: valeur} contenant
               les variables de FEATURES_FINALES.
    Retourne : dictionnaire (prediction 0/1, probabilité, libellé).
    """
    manquantes = [c for c in FEATURES_FINALES if c not in features]
    if manquantes:
        raise ValueError(f"Variables manquantes : {manquantes}")

    X = pd.DataFrame([features])[FEATURES_FINALES]
    for col in ["diag_1", "diag_2", "diag_3"]:
        X[col] = X[col].astype(str)

    proba = float(modele.predict_proba(X)[:, 1][0])
    prediction = int(proba >= seuil)

    return {
        "prediction": prediction,
        "probabilite": round(proba, 4),
        "libelle": (
            "Surveillance accrue" if prediction == 1 else "Surveillance normale"
        ),
    }
