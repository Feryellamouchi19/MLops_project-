from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model
)

CHEMIN_CSV = "diabetic_data.csv"
CHEMIN_MODELE = "modele_xgboost_surveillance.pkl"


def main():
    # 1. Préparation des données
    print("\n===== 1. PRÉPARATION DES DONNÉES =====")
    X_train_final, X_test_final, y_train, y_test = prepare_data(CHEMIN_CSV)

    # 2. Entraînement du modèle
    print("\n===== 2. ENTRAÎNEMENT DU MODÈLE =====")
    meilleur_xgb, X_val, y_val = train_model(X_train_final, y_train)

    # 3. Évaluation du modèle
    print("\n===== 3. ÉVALUATION DU MODÈLE =====")
    evaluate_model(meilleur_xgb, X_test_final, y_test)

    # 4. Sauvegarde du modèle
    print("\n===== 4. SAUVEGARDE DU MODÈLE =====")
    save_model(meilleur_xgb, chemin=CHEMIN_MODELE)


if __name__ == "__main__":
    main()
