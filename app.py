"""API REST - Exposition de la fonction predict() avec FastAPI."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict

MODEL_PATH = "modele_xgboost_surveillance.pkl"

app = FastAPI(
    title="API Surveillance - Patients diabétiques",
    version="1.0",
)

# Chargement du modèle depuis le disque au démarrage
try:
    modele, seuil = load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    modele, seuil = None, None
    print(f"Erreur de chargement du modèle : {e}")


class PatientFeatures(BaseModel):
    admission_source_id: int
    diabetesMed: str
    diag_1: str
    diag_2: str
    diag_3: str
    glimepiride: str
    glipizide: str
    insulin: str
    metformin: str
    number_emergency: int
    number_outpatient: int
    pioglitazone: str
    time_in_hospital: int

    model_config = {
        "json_schema_extra": {
            "example": {
                "admission_source_id": 7,
                "diabetesMed": "Yes",
                "diag_1": "250.83",
                "diag_2": "276",
                "diag_3": "401",
                "glimepiride": "No",
                "glipizide": "No",
                "insulin": "Steady",
                "metformin": "No",
                "number_emergency": 0,
                "number_outpatient": 0,
                "pioglitazone": "No",
                "time_in_hospital": 5,
            }
        }
    }


@app.get("/")
def root():
    return {"message": "API opérationnelle. Voir /docs"}


@app.post("/predict")
def predict_route(patient: PatientFeatures):
    """
    Prédit le besoin de surveillance d'un patient.

    Args: les 13 caractéristiques du patient (objet JSON).
    Returns: prédiction (0/1), probabilité et libellé.
    Raises: HTTPException si le modèle est absent ou la prédiction échoue.
    """
    if modele is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    try:
        return predict(modele, patient.model_dump(), seuil)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
