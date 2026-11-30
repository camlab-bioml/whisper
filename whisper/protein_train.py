# whisper/protein_train.py

import os

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

FDR_METHODS = ("individual", "grouped", "labelpermutation")


def _q_values(probs, eligible, decoy_probs, divisor):
    real = probs[eligible]
    d = np.sort(np.asarray(decoy_probs))
    uniq = np.unique(real)
    raw = {}
    for p in uniq:
        n_real = (real >= p).sum()
        n_dec = (len(d) - np.searchsorted(d, p, side="left")) / divisor
        raw[p] = min(n_dec / n_real if n_real > 0 else 1.0, 1.0)
    keys = np.sort(uniq)
    vals = np.empty(len(keys))
    vals[0] = raw[keys[0]]
    for i in range(1, len(keys)):
        vals[i] = min(raw[keys[i]], vals[i - 1])
    pos = np.clip(np.searchsorted(keys, probs, side="right") - 1, 0, len(keys) - 1)
    return vals[pos]


def _correlation_groups(df_eligible, feature_columns, n_groups):
    cont = [f for f in feature_columns if f != "zero_or_neg_fc"]
    dist = 1.0 - df_eligible[cont].corr(method="spearman").abs().to_numpy()
    np.fill_diagonal(dist, 0.0)
    labels = fcluster(linkage(squareform(dist, checks=False), method="average"),
                      t=n_groups, criterion="maxclust")
    groups = [[f for f, l in zip(cont, labels) if l == g] for g in sorted(set(labels))]
    return groups + [["zero_or_neg_fc"]]


def _grouped_decoys(df_eligible, feature_columns, groups, model, scaler, n_replicates):
    out = []
    for rep_i in range(n_replicates):
        for i, bait in enumerate(df_eligible["Bait"].unique()):
            np.random.seed(42 + rep_i * 1000 + i)
            decoy = df_eligible[df_eligible["Bait"] == bait].copy()
            n = len(decoy)
            for cols in groups:
                order = np.random.permutation(n)
                for col in cols:
                    decoy[col] = decoy[col].values[order]
            out.append(model.predict_proba(scaler.transform(decoy[feature_columns].values))[:, 1])
    return np.concatenate(out)


def _label_permutation_decoys(df_eligible, feature_columns, strong_baits,
                              n_pos, n_neg, n_permutations):
    df = df_eligible.reset_index(drop=True)
    X = df[feature_columns].values
    out = []
    for k in range(n_permutations):
        seed = 9000 + k
        rng = np.random.default_rng(seed)
        y = pd.Series(0, index=df.index)
        for bait in strong_baits:
            idx = df.index[df["Bait"] == bait].to_numpy()
            if len(idx) < n_pos + n_neg:
                continue
            picked = rng.choice(idx, n_pos + n_neg, replace=False)
            y.loc[picked[:n_pos]] = 1
            y.loc[picked[n_pos:]] = -1
        labeled = y[y != 0].index
        if labeled.empty:
            continue
        sc = StandardScaler()
        rf = RandomForestClassifier(n_estimators=100, random_state=seed)
        model = BaggingClassifier(estimator=rf, n_estimators=100, random_state=seed)
        model.fit(sc.fit_transform(X[labeled]), y.loc[labeled])
        out.append(model.predict_proba(sc.transform(X))[:, 1])
    return out

def train_and_score_protein(
    features_df: pd.DataFrame,
    initial_positives: int = 15,
    initial_negatives: int = 200,
    n_decoy_replicates: int = 30,
    fdr_method=None,
    n_groups: int = 3,
    n_label_permutations: int = 30,
    save_dir: str = ".",
    protein_out: str = "whisper_protein_scores.csv",
) -> pd.DataFrame:
    """
    Train a model at the protein level using hierarchical bait clustering,
    pseudo-label assignment, decoy-based monotonic FDR estimation, and global CV flagging.

    Parameters
    ----------
    features_df : pd.DataFrame
        DataFrame returned from protein_features.feature_engineering().
    initial_positives : int, default=15
        Number of initial positive preys to assign per strong bait.
    initial_negatives : int, default=200
        Number of initial negatives to assign per bait.
    n_decoy_replicates : int, default=30
        Number of independent feature permutations pooled into the decoy null.
        One shuffle is a single Monte Carlo sample of that null and is far too
        noisy at a stringent threshold; pooling N of them and dividing the
        decoy count by N estimates the same quantity with roughly 1/sqrt(N)
        the noise. This changes precision, not the definition of the null.
    fdr_method : str or list of str, optional
        Extra FDR estimates to add to the default `FDR` column. Any of
        "individual" (the default `FDR`, always computed), "grouped" (adds
        `FDR_grouped`) and "labelpermutation" (adds `FDR_labelpermutation`).
    n_groups : int, default=3
        Number of correlation groups the continuous features are clustered
        into for the grouped null.
    n_label_permutations : int, default=30
        Number of models refitted on random labels for the label-permutation
        null.
    save_dir : str, default="."
        Folder the scored table is written to (created if missing).
    protein_out : str, default="whisper_protein_scores.csv"
        File name of the scored table.

    Returns
    -------
    pd.DataFrame
        Scored table with predicted probabilities, FDR, and background flags.
    """

    if fdr_method is None:
        fdr_method = []
    elif isinstance(fdr_method, str):
        fdr_method = [fdr_method]
    unknown = [m for m in fdr_method if m not in FDR_METHODS]
    if unknown:
        raise ValueError(f"Unknown fdr_method {unknown}; choose from {list(FDR_METHODS)}")

    df_real = features_df.copy().sort_values(["Bait", "Prey"]).reset_index(drop=True)
    np.random.seed(42)

    if "is_inert" not in df_real.columns:
        print("WARNING: no is_inert column; treating every row as eligible")
        df_real["is_inert"] = False
    df_eligible = df_real[~df_real["is_inert"]]

    feature_columns = [
        'log_fold_change', 'snr', 'mean_diff', 'median_diff',
        'replicate_fold_change_sd', 'bait_cv', 'bait_control_sd_ratio',
        'zero_or_neg_fc',
    ]
    X_real = df_real[feature_columns].values

    # === Hierarchical clustering of baits ===
    bait_top50_stds = {
        bait: df_eligible[df_eligible['Bait'] == bait]['heuristic_score'].nlargest(50).std()
        for bait in df_real['Bait'].unique()
    }
    bait_names  = np.array(list(bait_top50_stds.keys()))
    bait_scores = np.array(list(bait_top50_stds.values())).reshape(-1, 1)

    if len(bait_names) > 2:
        linkage_matrix = linkage(bait_scores, method='ward')
        clusters = fcluster(linkage_matrix, t=2, criterion='maxclust')
    else:
        clusters = np.ones(len(bait_names), dtype=int)

    bait_cluster_map = {b: int(c) for b, c in zip(bait_names, clusters)}

    # determine strong cluster (largest size, then LOWER mean std)
    unique_clusters = np.unique(clusters)
    cluster_sizes = {c: int(np.sum(clusters == c)) for c in unique_clusters}
    cluster_means = {c: float(bait_scores[clusters == c].mean()) for c in unique_clusters}
    max_size = max(cluster_sizes.values())
    cands = [c for c, n in cluster_sizes.items() if n == max_size]
    strong_cluster_id = cands[0] if len(cands) == 1 else min(cands, key=lambda c: cluster_means[c])

    strong_baits = [b for b in bait_names if bait_cluster_map[b] == strong_cluster_id]

    # === Assign positives ===
    bait_scaled_positives = {
        bait: (initial_positives if bait in strong_baits else 0)
        for bait in df_real['Bait'].unique()
    }

    y_labels = pd.Series(0, index=df_real.index)
    for bait in df_real['Bait'].unique():
        bait_df = df_eligible[df_eligible['Bait'] == bait]
        N_pos = bait_scaled_positives[bait]

        if N_pos > 0:
            ranked = bait_df.sort_values('heuristic_score', ascending=False)
            elig_pos = ranked[ranked['single_rep_flag'] != 1]
            top_pos = elig_pos.index[:N_pos]
            y_labels.loc[top_pos] = 1

            remaining = bait_df.drop(index=top_pos, errors='ignore')
            bottom_neg = remaining['heuristic_score'].nsmallest(initial_negatives).index
            y_labels.loc[bottom_neg] = -1

    # === Train classifier ===
    labeled_idx = y_labels[y_labels != 0].index
    X_train = X_real[labeled_idx]
    y_train = y_labels.loc[labeled_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    bag_rf = BaggingClassifier(estimator=rf, n_estimators=100, random_state=42)
    bag_rf.fit(X_train_scaled, y_train)

    X_scaled = scaler.transform(X_real)
    df_real["predicted_probability"] = bag_rf.predict_proba(X_scaled)[:, 1]
    df_eligible = df_real[~df_real["is_inert"]]

    # === Decoy-based FDR estimation ===
    all_decoy_probs = []
    for rep_i in range(n_decoy_replicates):
        for i, bait in enumerate(df_eligible['Bait'].unique()):
            np.random.seed(42 + rep_i * 1000 + i)
            bait_df = df_eligible[df_eligible['Bait'] == bait]
            df_decoy = bait_df.copy()
            for col in feature_columns:
                df_decoy[col] = np.random.permutation(df_decoy[col].values)
            X_decoy = scaler.transform(df_decoy[feature_columns].values)
            all_decoy_probs.extend(bag_rf.predict_proba(X_decoy)[:, 1])

    all_decoy_probs = np.array(all_decoy_probs)
    unique_probs = np.unique(df_eligible["predicted_probability"].values)

    raw_fdr = {}
    for p in unique_probs:
        n_real = (df_eligible["predicted_probability"] >= p).sum()
        n_decoy = (all_decoy_probs >= p).sum() / n_decoy_replicates
        raw_fdr[p] = min(n_decoy / n_real if n_real > 0 else 1.0, 1.0)

    sorted_probs = np.sort(unique_probs)
    fdr_map = {sorted_probs[0]: raw_fdr[sorted_probs[0]]}
    for i in range(1, len(sorted_probs)):
        curr = sorted_probs[i]
        prev = sorted_probs[i - 1]
        fdr_map[curr] = min(raw_fdr[curr], fdr_map[prev])

    _fdr_keys = np.array(sorted(fdr_map))
    _fdr_vals = np.array([fdr_map[k] for k in _fdr_keys])
    _pos = np.clip(np.searchsorted(_fdr_keys,
                                   df_real["predicted_probability"].values,
                                   side="right") - 1, 0, len(_fdr_keys) - 1)
    df_real["FDR"] = _fdr_vals[_pos]

    probs = df_real["predicted_probability"].values
    eligible = ~df_real["is_inert"].values
    if "grouped" in fdr_method:
        groups = _correlation_groups(df_eligible, feature_columns, n_groups)
        decoys = _grouped_decoys(df_eligible, feature_columns, groups,
                                 bag_rf, scaler, n_decoy_replicates)
        df_real["FDR_grouped"] = _q_values(probs, eligible, decoys, n_decoy_replicates)
    if "labelpermutation" in fdr_method:
        decoys = _label_permutation_decoys(df_eligible, feature_columns, strong_baits,
                                           initial_positives, initial_negatives,
                                           n_label_permutations)
        df_real["FDR_labelpermutation"] = _q_values(probs, eligible,
                                                    np.concatenate(decoys), len(decoys))

    # === Global CV background flag ===
    if "global_cv" in df_real.columns:
        cv_thresh = np.nanpercentile(df_real["global_cv"], 25)
        df_real["global_cv_flag"] = df_real["global_cv"].apply(
            lambda cv: "likely background" if cv <= cv_thresh else ""
        )
    else:
        df_real["global_cv_flag"] = ""

    # === Save ===
    os.makedirs(save_dir, exist_ok=True)
    df_real.to_csv(os.path.join(save_dir, protein_out), index=False)
    return df_real
