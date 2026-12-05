"""Deploiements Prefect planifies (ateliers 3, 4 et 5).

Terminal 1 : prefect server start
Terminal 2 : python deploiement_prefect.py
Terminal 3 : prefect deployment ls
             prefect deployment run 'all/ml-pipeline-all'
             prefect deployment run 'api/ml-pipeline-api'
             prefect deployment run 'mlflow/ml-pipeline-mlflow'
"""

from prefect import serve

from pipeline_prefect import (
    all_flow,
    api_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    mlflow_flow,
    train_flow,
)

if __name__ == "__main__":
    serve(
        # Pipeline complet : tous les jours a 02:00
        all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["full-pipeline", "mlops"],
        ),
        train_flow.to_deployment(name="ml-pipeline-train", tags=["training", "mlops"]),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["code-quality", "mlops"]),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
        api_flow.to_deployment(name="ml-pipeline-api", tags=["api", "mlops"]),
        mlflow_flow.to_deployment(name="ml-pipeline-mlflow", tags=["tracking", "mlops"]),
    )
