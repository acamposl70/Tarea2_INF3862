import mlflow

seed_random = 2026
EXPERIMENT_NAME = "clasificacion_v6"

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment(EXPERIMENT_NAME)


# ─────────────────────────────────────────────────────────────
# 5. SELECCIÓN Y SERVING DEL MEJOR MODELO
#    Criterio: mayor accuracy_test entre los 6 runs del experimento
# ─────────────────────────────────────────────────────────────
client     = mlflow.tracking.MlflowClient()
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

# Recupera todos los runs del experimento ordenados por accuracy_test desc
runs = client.search_runs(
    experiment_ids = [experiment.experiment_id],
    filter_string  = "",
    order_by       = ["metrics.accuracy_test DESC"],
    max_results    = 1,
)

if not runs:
    raise RuntimeError("No se encontraron runs en el experimento.")

mejor_run    = runs[0]
mejor_run_id = mejor_run.info.run_id
mejor_acc    = mejor_run.data.metrics["accuracy_test"]
mejor_nombre = mejor_run.info.run_name

print(f"\n{'='*55}")
print(f"  Mejor run  : {mejor_nombre}")
print(f"  Run ID     : {mejor_run_id}")
print(f"  accuracy_test: {mejor_acc:.4f}")
print(f"{'='*55}\n")

# Detecta automáticamente si es árbol o random forest
artifact_path = (
    "random_forest"
    if mejor_nombre.startswith("random_forest")
    else "decision_tree"
)

model_uri = f"runs:/{mejor_run_id}/{artifact_path}"

print(model_uri)

# Registra como "MejorModelo" en Production
registered = mlflow.register_model(model_uri, "MejorModelo")

client.transition_model_version_stage(
    name    = "MejorModelo",
    version = registered.version,
    stage   = "Production",
)
print(f"Modelo '{mejor_nombre}' registrado como 'MejorModelo' v{registered.version} → Production")

# ── Serving (local, un solo comando) ─────────────────────────
# Levanta un REST endpoint en http://127.0.0.1:5001/invocations
# Ejecutar en terminal:
#
#   mlflow models serve \
#       --model-uri "models:/MejorModelo/Production" \
#       --port 5001 \
#       --no-conda
#
# O de forma programática desde Python:
#import subprocess, sys
#
#serve_cmd = [
#    sys.executable, "-m", "mlflow", "models", "serve",
#    "--model-uri", "models:/MejorModelo/Production",
#    "--port",      "5001",
#    "--no-conda",
#]
#print("\nIniciando servidor de inferencia...")
#print("  →", " ".join(serve_cmd))
#print("  Endpoint: http://127.0.0.1:5001/invocations\n")
#
## Lanza el servidor en segundo plano (no bloquea el script)
#server_process = subprocess.Popen(serve_cmd)
#print(f"Servidor arrancado (PID {server_process.pid}).")
#print("Para detenerlo: server_process.terminate()")