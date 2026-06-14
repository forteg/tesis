from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier


def get_modelos():
    """
    Modelos base para escenarios tabulares desbalanceados.
    Dejamos solo configuración estructural; el fine tuning
    se hace vía get_param_spaces() con RandomizedSearchCV.
    """

    modelos = {
        # =======================================================
        # 1. Logistic Regression (elastic net con saga)
        # =======================================================
        "Logistic Regression": LogisticRegression(
            random_state=42,
            solver="saga",       # necesario para elasticnet
            penalty="elasticnet",
            n_jobs=-1
            # C, l1_ratio, max_iter, class_weight -> en param_spaces
        ),

        # =======================================================
        # 2. Perceptron
        # =======================================================
        "Perceptron": Perceptron(
            random_state=42,
            # max_iter, alpha, penalty, l1_ratio, etc. -> en param_spaces
            # dejo early_stopping y validation_fraction en el espacio
        ),

        # =======================================================
        # 3. Random Forest
        # =======================================================
        "Random Forest": RandomForestClassifier(
            random_state=42,
            n_jobs=-1
            # n_estimators, max_depth, min_samples_*, max_features,
            # class_weight -> en param_spaces
        ),

        # =======================================================
        # 4. SVM
        # =======================================================
        "SVM": SVC(
            random_state=42,
            probability=False
            # C, gamma, kernel, class_weight -> en param_spaces
        ),

        # =======================================================
        # 5. XGBoost
        # =======================================================
        "XGBoost": XGBClassifier(
            random_state=42,
            tree_method="hist",    # rápido en CPU
            eval_metric="logloss",
            n_jobs=-1
            # n_estimators, max_depth, learning_rate, subsample,
            # colsample_bytree, reg_lambda, reg_alpha, etc. -> param_spaces
            # scale_pos_weight mejor fijarlo fuera según el desbalance real
        ),
    }

    return modelos