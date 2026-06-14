import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
from scipy.stats import ortho_group


def data_sintetica_make_classification(
    n_muestras: int,
    n_caracteristicas: int,
    porcentaje_correlacion: float,
    porcentaje_solapamiento: float,
    desbalance: float,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Genera un conjunto de datos sintético controlando correlación, solapamiento y desbalance.

    Parámetros
    ----------
    n_muestras : int
        Número total de muestras a generar.
    n_caracteristicas : int
        Número de características (features).
    porcentaje_correlacion : float
        Nivel de correlación entre features (0–100).
    porcentaje_solapamiento : float
        Nivel de solapamiento entre clases (0–100).
    desbalance : float
        Proporción de la clase minoritaria (ej. 0.1 para 10%).
    modo : str, opcional
        Modo de relación entre características ("linear" o "nonlinear").
    random_state : int, opcional
        Semilla aleatoria.

    Retorna
    -------
    df : pd.DataFrame
        DataFrame con las columnas feature_1, feature_2, ..., feature_n y clase.
    """

    # ============================
    # Definir proporción de clases
    # ============================
    if desbalance > 0.5:
        desbalance = 1 - desbalance  # asegurar minoritaria
    pesos = [1 - desbalance, desbalance]

    # ============================
    #Definir correlación entre features
    # ============================
    rho = porcentaje_correlacion / 100
    cov = rho * np.ones((n_caracteristicas, n_caracteristicas)) + (1 - rho) * np.eye(n_caracteristicas)

    # Rotación aleatoria para evitar colinealidad perfecta
    R = ortho_group.rvs(n_caracteristicas, random_state=random_state)
    cov_real = R.T @ cov @ R

    # ============================
    # Definir solapamiento real
    # ============================
    separacion = max(0.1, 3.0 - (porcentaje_solapamiento / 40))

    # ============================
    # Generar dataset base
    # ============================
    X, y = make_classification(
        n_samples=n_muestras,
        n_features=n_caracteristicas,
        n_informative=max(2, int(n_caracteristicas * 0.6)),
        n_redundant=int(n_caracteristicas * 0.2),
        n_repeated=0,
        n_clusters_per_class=2,
        class_sep=separacion,
        weights=pesos,
        random_state=random_state
    )

    # ============================
    #  Aplicar correlación real
    # ============================
    X = np.random.multivariate_normal(np.zeros(n_caracteristicas), cov_real, size=n_muestras) + X

    # ============================
    #  Escalar datos
    # ============================
    X = StandardScaler().fit_transform(X)

    # ============================
    #  Armar DataFrame final
    # ============================
    df = pd.DataFrame(X, columns=[f"feature_{i+1}" for i in range(n_caracteristicas)])
    df["clase"] = y

    return df

