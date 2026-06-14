from scipy.stats import loguniform

def get_param_spaces():
    """
    Espacios de búsqueda de hiperparámetros para cada modelo.
    Pensados para RandomizedSearchCV (listas + distribuciones loguniform).
    """

    param_spaces = {
        # =======================================================
        # 1. Logistic Regression
        #    
        # =======================================================
        "Logistic Regression": {
            "C": loguniform(1e-3, 1e2),      # [0.001, 100] en escala log
            "l1_ratio": [0.1, 0.3, 0.5, 0.7],
            "max_iter": [300, 500, 800],
         
            "class_weight": ["balanced", None],
        },

        # =======================================================
        # 2. Perceptron
        # =======================================================
        "Perceptron": {
            "alpha": loguniform(1e-5, 1e-2),  # regularización
            "l1_ratio": [0.1, 0.3, 0.5, 0.7],
            "penalty": ["l2", "l1", "elasticnet"],
            "max_iter": [300, 500, 800],
            "early_stopping": [True],        
            "n_iter_no_change": [3, 5, 8],
            "validation_fraction": [0.1, 0.15, 0.2],
        },

        # =======================================================
        # 3. Random Forest
        # =======================================================
        "Random Forest": {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 8, 12, 16, 20],
            "min_samples_split": [2, 4, 6, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", 0.5],
            "class_weight": ["balanced_subsample", "balanced", None],
        },

        # =======================================================
        # 4. SVM
        # =======================================================
        "SVM": {
            "C": loguniform(1e-2, 1e2),      
            "gamma": ["scale", "auto"],
            "kernel": ["rbf", "linear"],
            "class_weight": ["balanced", None],
        },

        # =======================================================
        # 5. XGBoost
        
        # =======================================================
        "XGBoost": {
            "n_estimators": [100, 150, 200],
            "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.03, 0.05, 0.07, 0.1],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "min_child_weight": [1, 3, 5],
            "reg_lambda": [0.0, 0.5, 1.0, 2.0],   # L2
            "reg_alpha": [0.0, 0.1, 0.5, 1.0],   # L1

        }
    }

    return param_spaces