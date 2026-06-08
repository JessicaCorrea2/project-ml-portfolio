
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    f1_score
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "summary.csv")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def save_model_summary(
    model_name,
    task,
    dataset,
    accuracy=None,
    f1_score_value=None,
    final_loss=None,
    epochs=None,
    params=None,
    training_time_seconds=None,
    notes=""
):
    """
    Guarda las métricas principales de cada modelo en results/summary.csv.
    Si el modelo ya existe, reemplaza su fila.
    """

    columns = [
        "model_name",
        "task",
        "dataset",
        "accuracy",
        "f1_score",
        "final_loss",
        "epochs",
        "params",
        "training_time_seconds",
        "notes"
    ]

    new_row = pd.DataFrame([{
        "model_name": model_name,
        "task": task,
        "dataset": dataset,
        "accuracy": accuracy,
        "f1_score": f1_score_value,
        "final_loss": final_loss,
        "epochs": epochs,
        "params": params,
        "training_time_seconds": training_time_seconds,
        "notes": notes
    }])

    if os.path.exists(SUMMARY_PATH):
        summary = pd.read_csv(SUMMARY_PATH)

        for col in columns:
            if col not in summary.columns:
                summary[col] = None

        summary = summary[summary["model_name"] != model_name]
        summary = pd.concat([summary, new_row], ignore_index=True)
    else:
        summary = new_row

    summary.to_csv(SUMMARY_PATH, index=False)
    print(f"Métricas guardadas para el modelo: {model_name}")


def plot_learning_curves(history, model_name):
    """
    Grafica y guarda curvas de pérdida y accuracy.
    """

    safe_name = model_name.lower().replace(" ", "_")

    if "loss" in history.history:
        plt.figure(figsize=(8, 5))
        plt.plot(history.history["loss"], label="Train loss")

        if "val_loss" in history.history:
            plt.plot(history.history["val_loss"], label="Validation loss")

        plt.title(f"Curva de pérdida - {model_name}")
        plt.xlabel("Épocas")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)

        path = os.path.join(FIGURES_DIR, f"{safe_name}_loss_curve.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.show()

        print(f"Curva de pérdida guardada en: {path}")

    if "accuracy" in history.history:
        plt.figure(figsize=(8, 5))
        plt.plot(history.history["accuracy"], label="Train accuracy")

        if "val_accuracy" in history.history:
            plt.plot(history.history["val_accuracy"], label="Validation accuracy")

        plt.title(f"Curva de accuracy - {model_name}")
        plt.xlabel("Épocas")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)

        path = os.path.join(FIGURES_DIR, f"{safe_name}_accuracy_curve.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.show()

        print(f"Curva de accuracy guardada en: {path}")


def evaluate_classification(y_true, y_pred, class_names, model_name):
    """
    Calcula F1-score, muestra reporte de clasificación y guarda matriz de confusión.
    """

    safe_name = model_name.lower().replace(" ", "_")

    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, values_format="d")
    plt.title(f"Matriz de confusión - {model_name}")

    path = os.path.join(FIGURES_DIR, f"{safe_name}_confusion_matrix.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Matriz de confusión guardada en: {path}")
    print("\nReporte de clasificación:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))

    f1 = f1_score(y_true, y_pred, average="weighted")
    return f1


def count_model_params(model):
    """
    Devuelve la cantidad de parámetros del modelo.
    """

    try:
        return model.count_params()
    except Exception:
        return None
