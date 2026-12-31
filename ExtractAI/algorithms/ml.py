from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import cross_val_score, KFold, GroupKFold

import numpy as np
import pandas as pd

from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression


# Make sure the correct plots import is used in YOUR repo layout.
try:
    from ExtractAI.helper import plots
except Exception:
    from helper import plots

debug_flag = False
LOW_VAR_THRESHOLD = 0.05    # Final-experiment low-variance threshold
MIN_MI_FEATURES = 4         # Minimum features to select with MI
MIN_SFS_FEATURES = 2        # Minimum features to select with SFS

def _estimators(estimator):
    estimators = {
        "Decision_Tree_regressor": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Extra_Tree_regressor": ExtraTreeRegressor(max_depth=5, random_state=42),
        "Random_Forest_regressor": RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
        "Linear_regressor": LinearRegression(),
        "Gradient_Boosting_regressor": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
        "Hist_Gradient_Boosting_regressor": HistGradientBoostingRegressor(max_depth=5, max_iter=300, learning_rate=0.05, l2_regularization=0.1, random_state=42),
        "Extra_Trees_regressor": ExtraTreesRegressor(n_estimators=100, max_depth=5, random_state=42),
    }

    return estimators.get(estimator, None) if estimator else estimators 

def _test_sfs_estimators(data, target, n_features_to_select=2, out_dir=None, bench_name=None):
    for name, est in _estimators(None).items():
        print(f"\n[FE] Testing SFS with estimator: {name}")
        try:
            _ = sfs_application(data, target, n_features_to_select=n_features_to_select, estimator=est, estimator_name=name, out_dir=out_dir, bench_name=bench_name)
        except Exception as e:
            print(f"[FE] Error with estimator {name}: {e}")
    


def _OLD_sfs_application(data, target, n_features_to_select=2):      # apply the sequential forward selection to the data
    # Validate input data
    if data.shape[1] < n_features_to_select:
        print(f"[FE] Warning: Requested {n_features_to_select} features but only {data.shape[1]} available")
        n_features_to_select = data.shape[1]
    
    # Check for zero-variance features
    zero_var_cols = data.var() == 0
    if zero_var_cols.any():
        zero_var_names = data.columns[zero_var_cols].tolist()
        print(f"[FE] Error: SFS received zero-variance features: {zero_var_names}")
        raise ValueError(f"Cannot perform SFS with zero-variance features: {zero_var_names}")
    
    estimator = HistGradientBoostingRegressor(
                                            max_depth=5,        # Moderate depth to avoid overfitting small dataset
                                            max_iter=300,       # Enough boosting iterations for convergence
                                            learning_rate=0.05, # Conservative learning rate for stability
                                            l2_regularization=0.1, # Helps small dataset stability
                                            random_state=42)  # Added random state for reproducibility

    #estimator = DecisionTreeRegressor(max_depth=5, random_state=42)

    sfs = SequentialFeatureSelector(estimator, 
                                    n_features_to_select=n_features_to_select,
                                    direction='forward',
                                    scoring="r2", # or "r2" for regression "neg_mean_squared_error"
                                    n_jobs=-1)
    filtered_data = sfs.fit_transform(data, target)
    selected_indices = sfs.get_support(indices=True)
    
    # Validate selected features
    selected_features = data.columns[selected_indices]
    print(f"[FE] ✅ SFS: Selected {len(selected_indices)} features: {list(selected_features)}")
    for i, feat in enumerate(selected_features):
        feat_var = data[feat].var()
        print(f"  {feat}: variance={feat_var:.6f}")
    
    return filtered_data, selected_indices

def sfs_application(
    data: pd.DataFrame,
    target: np.ndarray,
    n_features_to_select: int = MIN_SFS_FEATURES,
    estimator=None,
    cv: int = 5,
    out_dir: str = None,
    bench_name: str = None,
    estimator_name: str = None,
    groups=None,
):
    if data.shape[1] < n_features_to_select:
        print(f"[FE] Warning: requested {n_features_to_select} but only {data.shape[1]} features available")
        n_features_to_select = data.shape[1]

    # sanity checks
    zero_var = data.var() == 0
    if zero_var.any():
        names = data.columns[zero_var].tolist()
        raise ValueError(f"Cannot perform SFS with zero-variance features: {names}")

    if estimator is None:
        estimator = DecisionTreeRegressor(max_depth=5, random_state=42)

    remaining = list(data.columns)
    selected = []
    history = []

    # CV splitter (deterministic)
    if groups is None:
        splitter = KFold(n_splits=cv, shuffle=True, random_state=42)
    else:
        n_groups = len(np.unique(groups))
        if n_groups < 2:
            raise ValueError("SFS requires at least two scenario groups")
        splitter = GroupKFold(n_splits=min(cv, n_groups))

    for k in range(1, n_features_to_select + 1):
        best_feat, best_score = None, -np.inf
        for feat in remaining:
            cols = selected + [feat]
            Xk = data[cols].values
            # R² can be negative; that's fine—use as is for comparison
            scores = cross_val_score(estimator, Xk, target, scoring="r2", cv=splitter, groups=groups, n_jobs=None)
            score = float(np.mean(scores))
            if score > best_score:
                best_score = score
                best_feat = feat

        if best_feat is None:
            break

        selected.append(best_feat)
        remaining.remove(best_feat)
        history.append({"k": k, "score": best_score, "added": best_feat})

    # plot the SFS path if requested
    if out_dir and bench_name:
        try:
            if estimator_name:
                bench_name = f"{bench_name}_{estimator_name}"
            plots.plot_sfs_path(history, out_dir, bench_name, metric_name="R2")
        except Exception as e:
            print(f"[FE] plot_sfs_path failed: {e}")

    selected_indices = [data.columns.get_loc(c) for c in selected]
    filtered_data = data.iloc[:, selected_indices]

    print(f"[FE] ✅ SFS: Selected {len(selected_indices)} features: {selected}")
    for c in selected:
        print(f"  {c}: variance={data[c].var():.6f}")

    return filtered_data, selected_indices, history


def mi_application(
    data: pd.DataFrame,
    target: np.ndarray,
    n_features_to_select: int = MIN_MI_FEATURES,
    out_dir: str = None,
    bench_name: str = None,
):
    """
    Mutual information selection; returns MI scores as a dict so we can plot.
    """
    if data.shape[1] < n_features_to_select:
        print(f"[FE] Warning: requested {n_features_to_select} but only {data.shape[1]} features available")
        n_features_to_select = data.shape[1]

    zero_var = data.var() == 0
    if zero_var.any():
        names = data.columns[zero_var].tolist()
        raise ValueError(f"Cannot perform MI with zero-variance features: {names}")

    mi_scores = mutual_info_regression(data, target, random_state=42)
    mi_dict = {feat: float(s) for feat, s in zip(data.columns, mi_scores)}

    # plot MI ranking if requested
    if out_dir and bench_name:
        try:
            plots.plot_mi_scores(mi_dict, out_dir, bench_name, top_n=min(30, len(mi_dict)))
        except Exception as e:
            print(f"[FE] plot_mi_scores failed: {e}")

    top_idx = np.argsort(mi_scores)[-n_features_to_select:]
    filtered_data = data.iloc[:, top_idx]

    selected_features = data.columns[top_idx]
    print(f"[FE] ✅ MI: Selected {len(top_idx)} features: {list(selected_features)}")
    for idx in top_idx:
        nm = data.columns[idx]
        print(f"  {nm}: MI_score={mi_scores[idx]:.6f}, variance={data.iloc[:, idx].var():.6f}")

    return filtered_data, top_idx, mi_dict


def ml_combined(
    data: pd.DataFrame,
    target: np.ndarray,
    n_features_to_select=None,
    out_dir: str = None,
    bench_name: str = None,
    groups=None,
):
    """
    MI -> SFS, with plots generated at each step when out_dir & bench_name are provided.
    """
    if n_features_to_select is None:
        n_features_to_select = [MIN_MI_FEATURES, MIN_SFS_FEATURES]

    mi_feats, sfs_feats = n_features_to_select

    mi_data, mi_indices, _mi_dict = mi_application(
        data, target, n_features_to_select=mi_feats,
        out_dir=out_dir, bench_name=bench_name
    )

    if debug_flag:
        print(f"⚠️ [DEBUG] Validating SFS estimator:")
        _test_sfs_estimators(mi_data, target, n_features_to_select=sfs_feats, out_dir=out_dir, bench_name=bench_name)

    final_data, sfs_rel_idx, _hist = sfs_application(
        mi_data, target, n_features_to_select=sfs_feats,
        out_dir=out_dir, bench_name=bench_name, groups=groups
    )
    
    final_indices = [mi_indices[i] for i in sfs_rel_idx]

    print(f"[FE] ✅ Combined ML: MI selected {len(mi_indices)} features, SFS refined to {len(final_indices)}")
    return final_data, final_indices


def apply_ml_relevant_features(
    data: pd.DataFrame,
    config: dict,
    baseline_metric: str = "ev_value",
    base_feats: int = 4,
    logger=None,
    out_dir: str = None,
    bench_name: str = None,
):

    use_mi = config.get("use_mi", False)
    use_sfs = config.get("use_sfs", True)

    if data.empty:
        raise ValueError("Input data is empty")
    if baseline_metric not in data.columns:
        raise ValueError(f"Baseline metric '{baseline_metric}' not found in data columns")

    df_baseline = data[data["scenario"] == "solo"].copy()
    df_interf = data[data["scenario"] != "solo"].copy()
    if df_baseline.empty:
        raise ValueError("No baseline ('solo') scenario found in data")
    if df_interf.empty:
        raise ValueError("No interference scenarios found in data")

    print(f"[FE] ML Feature Selection: {len(df_baseline)} baseline samples, {len(df_interf)} interference samples")

    # baseline lookup
    baseline = {}
    for _, r in df_baseline.iterrows():
        if not pd.isna(r[baseline_metric]):
            baseline[r["ev_name"]] = r[baseline_metric]

    # build target (relative impact)
    impacts, valid_rows = [], []
    for idx, r in df_interf.iterrows():
        ev = r["ev_name"]
        if ev not in baseline:
            continue
        b = baseline[ev]; y = r[baseline_metric]
        if pd.isna(y) or pd.isna(b) or b == 0:
            continue
        impacts.append(y / b)
        valid_rows.append(idx)

    if not impacts:
        raise ValueError("No valid interference impact measurements found")

    df_interf_valid = df_interf.loc[valid_rows].copy()
    target = np.asarray(impacts, dtype=float)

    metadata_cols = ["scenario", "ev_name", "ev_number"]
    feature_cols = [c for c in df_interf_valid.columns if c not in metadata_cols and c != baseline_metric]
    X = df_interf_valid[feature_cols].copy()
    Y_meta = df_interf_valid[metadata_cols].copy()

    if X.isnull().any().any():
        print("[FE] Warning: NaN in features; filling with median")
        X = X.fillna(X.median())

    # prune low/zero variance
    var = X.var()
    low = var[var < LOW_VAR_THRESHOLD].index.tolist()
    if low:
        print(f"[FE] Removing {len(low)} low-variance features: {low}")
        if len(low) == X.shape[1]:
            raise ValueError("All features have low variance; cannot proceed with feature selection")
        elif len(low) <= X.shape[1]//2:
            print(f"[FE] ⚠️ Warning: More than half features are low-variance; removing only first quarter")
            X = X.drop(columns=low)
        else:
            print(f"[FE] ⚠️ Warning: Removing low-variance features: {low[:X.shape[1]//4]}")
            X = X.drop(columns=low[:X.shape[1]//4])
    const = [c for c in X.columns if X[c].nunique() <= 1]
    if const:
        print(f"[FE] Removing {len(const)} constant features: {const}")
        if len(const) == X.shape[1]:
            raise ValueError("All features are constant; cannot proceed with feature selection")
        elif len(const) <= X.shape[1]//4:
            print(f"[FE] ⚠️ Warning: Removing constant features: {const}")
            X = X.drop(columns=const)
        else:
            X = X.drop(columns=const[:X.shape[1]//4])

    if X.shape[1] == 0:
        raise ValueError("No valid features after variance filtering")

    print(f"[FE] Feature matrix after cleaning: {X.shape}; features={list(X.columns)}")

    try:
        if use_mi and use_sfs:
            mi_feats = config.get("mi_feats", base_feats)
            sfs_feats = config.get("sfs_feats", max(1, base_feats // 2))
            end_X, end_idx = ml_combined(
                X, target,
                n_features_to_select=[mi_feats, sfs_feats],
                out_dir=out_dir, bench_name=bench_name,
                groups=df_interf_valid["scenario"].to_numpy()
            )
        elif use_mi:
            mi_feats = config.get("mi_feats", base_feats)
            end_X, end_idx, _mi = mi_application(
                X, target, n_features_to_select=mi_feats,
                out_dir=out_dir, bench_name=bench_name
            )
        else:
            sfs_feats = config.get("sfs_feats", base_feats)
            end_X, end_idx, _hist = sfs_application(
                X, target, n_features_to_select=sfs_feats,
                out_dir=out_dir, bench_name=bench_name,
                groups=df_interf_valid["scenario"].to_numpy()
            )

            if debug_flag:
                print(f"⚠️ [DEBUG] Validating SFS estimator:")
                _test_sfs_estimators(X, target, n_features_to_select=sfs_feats, out_dir=out_dir, bench_name=bench_name)

    except Exception as e:
        raise RuntimeError(f"Feature selection failed for {bench_name}: {e}") from e

    filtered_stats = [X.columns[i] for i in end_idx]

    # logging (if provided)
    method_name = "MI + SFS" if (use_mi and use_sfs) else ("MI" if use_mi else "SFS")
    if logger is not None:
        logger.info(f"====== ML Relevant Features by {method_name} ======")
        logger.info(f"Input: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"Output: {len(end_idx)} selected features")
        logger.info(f"Selected Features: {filtered_stats}")
        logger.info(f"Feature Indices: {end_idx}")
        logger.info(f"Target stats: mean={target.mean():.3f}, std={target.std():.3f}, "
                    f"range=[{target.min():.3f}, {target.max():.3f}]")
        logger.info("====== END ======")

    # keep same return signature you already use
    final_dataset = pd.concat([Y_meta.reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    return final_dataset, end_idx, filtered_stats
