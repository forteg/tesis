import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    balanced_accuracy_score, precision_recall_curve, auc
)

def evaluar_modelos(modelos, X_train, y_train, X_test, y_test):
    results = {}
    for name, model in modelos.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        # Probabilidades o scores
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X_test)
            probs = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        else:
            probs = preds

        # PR-AUC
        try:
            precision_curve, recall_curve, _ = precision_recall_curve(y_test, probs, pos_label=1)
            pr_auc = auc(recall_curve, precision_curve)
        except Exception:
            pr_auc = np.nan

        results[name] = {
            "predictions": preds,
            "f1": f1_score(y_test, preds, average='binary'),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
            "balanced_acc": balanced_accuracy_score(y_test, preds),
            "pr-auc": pr_auc
        }
    return results

def results_to_dataframe(results):
    """Convierte el diccionario de resultados en un DataFrame"""
    return pd.DataFrame([
        {
            "Modelo": name,
            "F1-Score": r["f1"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "Balanced": r["balanced_acc"],
            "PR": r["pr-auc"]
        }
        for name, r in results.items()
    ])

