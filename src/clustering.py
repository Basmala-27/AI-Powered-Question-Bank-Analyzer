from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import davies_bouldin_score, silhouette_score

from src.classification import build_feature_preprocessor, prepare_feature_frame


def run_clustering_comparison(
    df: pd.DataFrame,
    feature_cols: List[str],
    text_cols: List[str],
    numeric_cols: List[str],
    categorical_cols: List[str],
    n_clusters: int = 5,
    max_rows: int = 3000,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare K-Means, Agglomerative Clustering, and DBSCAN with 2D SVD projection."""
    work = df.sample(n=min(len(df), max_rows), random_state=random_state).reset_index(drop=True)
    text_set = set(text_cols)
    num_cols = [c for c in feature_cols if c in numeric_cols and c not in text_set]
    cat_cols = [c for c in feature_cols if c in categorical_cols and c not in text_set]
    txt_cols = [c for c in feature_cols if c in text_set]

    X = prepare_feature_frame(work, feature_cols, txt_cols, num_cols, cat_cols)
    prep = build_feature_preprocessor(num_cols, cat_cols, txt_cols, scaler_name="standard", max_tfidf_features=1500)
    Z = prep.fit_transform(X)

    n_comp = min(20, max(2, Z.shape[1] - 1)) if Z.shape[1] > 2 else 2
    svd = TruncatedSVD(n_components=n_comp, random_state=random_state)
    Z_dense = svd.fit_transform(Z) if Z.shape[1] > 2 else (Z.toarray() if hasattr(Z, "toarray") else Z)

    algos = [
        ("K-Means", KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)),
        ("Agglomerative", AgglomerativeClustering(n_clusters=n_clusters)),
        ("DBSCAN", DBSCAN(eps=0.9, min_samples=8)),
    ]

    metrics = []
    best_labels = np.zeros(len(work), dtype=int)
    best_sil = -2.0

    for name, algo in algos:
        labels = algo.fit_predict(Z_dense)
        unique_lbls = set(labels) - {-1}
        assigned = labels != -1
        if len(unique_lbls) >= 2 and len(unique_lbls) < int(assigned.sum()):
            sil = float(silhouette_score(Z_dense[assigned], labels[assigned]))
            db = float(davies_bouldin_score(Z_dense[assigned], labels[assigned]))
        else:
            sil = np.nan
            db = np.nan
        metrics.append(
            {
                "Algorithm": name,
                "Clusters_Found": len(unique_lbls),
                "Noise_Points": int((labels == -1).sum()),
                "Silhouette_Score": round(sil, 4) if not np.isnan(sil) else np.nan,
                "Davies_Bouldin": round(db, 4) if not np.isnan(db) else np.nan,
            }
        )
        if not np.isnan(sil) and sil > best_sil:
            best_sil = sil
            best_labels = labels

    proj_df = pd.DataFrame(
        {
            "component_1": Z_dense[:, 0],
            "component_2": Z_dense[:, 1] if Z_dense.shape[1] > 1 else 0.0,
            "cluster": best_labels.astype(str),
        }
    )
    for col in feature_cols[:3]:
        proj_df[col] = work[col].astype(str).str.slice(0, 90)

    return pd.DataFrame(metrics), proj_df
