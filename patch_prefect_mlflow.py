"""Ajoute la task et le flow `mlflow` dans pipeline_prefect.py (Atelier 5)."""

import shutil
from pathlib import Path

FICHIER = Path("pipeline_prefect.py")
src = FICHIER.read_text(encoding="utf-8")

if "start_mlflow_ui" in src:
    raise SystemExit("Le flow mlflow existe deja dans pipeline_prefect.py")


def remplacer(texte, ancre, nouveau):
    if texte.count(ancre) != 1:
        raise SystemExit(f"Ancre introuvable ou ambigue :\n{ancre}")
    return texte.replace(ancre, nouveau)


# 1. Task : lancer l'interface MLflow
src = remplacer(
    src,
    "# ---------------------------------------------------------------- FLOWS\n",
    '''@task(name="Lancer MLflow UI")
def start_mlflow_ui(host="0.0.0.0", port=5000):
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


# ---------------------------------------------------------------- FLOWS
''',
)

# 2. Flow mlflow
src = remplacer(
    src,
    '@flow(name="api")\ndef api_flow():\n    start_api()\n',
    '@flow(name="api")\ndef api_flow():\n    start_api()\n\n\n'
    '@flow(name="mlflow")\ndef mlflow_flow():\n    start_mlflow_ui()\n',
)

# 3. Table des flows
src = remplacer(
    src,
    '    "api": api_flow,\n',
    '    "api": api_flow,\n    "mlflow": mlflow_flow,\n',
)

shutil.copy(FICHIER, "pipeline_prefect_avant_mlflow.py")
FICHIER.write_text(src, encoding="utf-8")
print("OK : flow mlflow ajoute (sauvegarde : pipeline_prefect_avant_mlflow.py)")
