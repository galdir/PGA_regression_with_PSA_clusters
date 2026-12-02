import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


def remove_outliers(df: pd.DataFrame, features: list, n_neighbors: int = 200, contamination: float = 0.001) -> pd.DataFrame:
    """
    Aplica o StandardScaler seguido do LocalOutlierFactor (LOF) 
    para remoção de outliers de acordo com o código original.
    """
    df_clean = df.copy()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[features])
    
    clf = LocalOutlierFactor(contamination=contamination, n_neighbors=n_neighbors)
    outlier_labels = clf.fit_predict(X_scaled)
    
    # lof retorna 1 para inliers e -1 para outliers
    inliers_mask = outlier_labels == 1
    
    return df_clean[inliers_mask].copy().reset_index(drop=True)