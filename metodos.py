import numpy as np
from sklearn.cluster import KMeans
from imblearn.over_sampling import (
    SMOTE, BorderlineSMOTE, KMeansSMOTE, ADASYN, RandomOverSampler
)

# GAN pipeline universal preentrenada
from GAN import gan_pipeline


def resampling_method(method, X_train, y_train, target_ratio=1.0, gan_params=None):
    """
    Unifica SMOTE, BorderlineSMOTE, KMeansSMOTE, ADASYN, RandomOverSampler
    y nuestra GAN UNIVERSAL PREENTRENADA.

    Parámetros:
    -----------
    method : str
        Nombre del método ('gan', 'smote', 'adasyn', etc.)
    X_train, y_train :
        Datos de entrada
    target_ratio : float
        Ratio final (solo para métodos tradicionales)
    gan_params : dict
        Parámetros simples para GAN:
            - nivel (solo logging)
            - minority_class
            - seed
            - verbose
    """

    method = method.lower().strip()
    gan_params = gan_params or {}

    # Parámetros simples (los únicos que la GAN universal acepta)
    nivel = gan_params.get("nivel", "media")
    minority_class = gan_params.get("minority_class", 1)
    seed = gan_params.get("seed", 42)
    verbose = gan_params.get("verbose", False)

    # ======================================================
    # Métodos clásicos (sin cambios)
    # ======================================================
    if method == "smote":
        return SMOTE(
            random_state=42,
            sampling_strategy=target_ratio
        ).fit_resample(X_train, y_train)

    if method == "bordersmote":
        return BorderlineSMOTE(
            random_state=42,
            sampling_strategy=target_ratio
        ).fit_resample(X_train, y_train)

    if method == "kmeansmote":
        kmeans = KMeans(n_clusters=3, random_state=42)
        return KMeansSMOTE(
            random_state=42,
            cluster_balance_threshold=0.0001,
            kmeans_estimator=kmeans,
            sampling_strategy=target_ratio
        ).fit_resample(X_train, y_train)

    if method == "adasyn":
        return ADASYN(
            random_state=42,
            sampling_strategy=target_ratio
        ).fit_resample(X_train, y_train)

    if method == "random":
        return RandomOverSampler(
            random_state=42,
            sampling_strategy=target_ratio
        ).fit_resample(X_train, y_train)

    if method == "none":
        return X_train.copy(), y_train.copy()

    # ======================================================
    # MÉTODO GAN UNIVERSAL PREENTRENADA
    # ======================================================
    if method == "gan":
        print(f" → Ejecutando GAN universal preentrenada (nivel={nivel})")

        X_bal, y_bal = gan_pipeline(
            X_train,
            y_train,
            minority_class=minority_class,
            seed=seed,
            verbose=verbose,

        )

        return X_bal, y_bal

    # ======================================================
    # Error si el método no existe
    # ======================================================
    raise ValueError(f"Método de oversampling desconocido: {method}")