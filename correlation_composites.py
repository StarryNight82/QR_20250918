
import numpy as np
from typing import Optional, Dict, Any

# Optional Polars typing (graceful if not installed)
try:
    import polars as pl
    _HAS_PL = True
except Exception:
    pl = None
    _HAS_PL = False

def _to_numpy_2d(X) -> np.ndarray:
    """
    Accepts: NumPy ndarray (T×N), Polars DataFrame (T rows, N cols), or anything with .to_numpy()
    Returns: float64 NumPy array with shape (T, N), with rows having NaNs dropped listwise.
    """
    if _HAS_PL and isinstance(X, pl.DataFrame):
        arr = X.to_numpy()
    elif isinstance(X, np.ndarray):
        arr = X
    else:
        # Try duck-typed .to_numpy()
        arr = np.asarray(X.to_numpy())
    if arr.ndim != 2:
        raise ValueError("Input must be 2D, shape (T, N).")
    # Drop rows containing NaN/inf
    mask = np.isfinite(arr).all(axis=1)
    return arr[mask].astype(float)

def _corr_matrix(arr: np.ndarray) -> np.ndarray:
    # returns N×N correlation matrix
    return np.corrcoef(arr, rowvar=False)

def _portfolio_vol(cov: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(w @ cov @ w))

def _distance_correlation_1d(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute distance correlation between two 1D arrays (same length).
    Complexity: O(T^2) in time and memory.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size != y.size:
        raise ValueError("Length mismatch in distance correlation inputs.")
    n = x.size
    if n < 3:
        return 0.0
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    A = a - a.mean(axis=1, keepdims=True) - a.mean(axis=0, keepdims=True) + a.mean()
    B = b - b.mean(axis=1, keepdims=True) - b.mean(axis=0, keepdims=True) + b.mean()
    dCov2 = (A * B).sum() / (n * n)
    dVarX = (A * A).sum() / (n * n)
    dVarY = (B * B).sum() / (n * n)
    if dVarX <= 0 or dVarY <= 0:
        return 0.0
    return float(np.sqrt(dCov2) / np.sqrt(np.sqrt(dVarX * dVarY)))

def _avg_distance_correlation(arr: np.ndarray, max_T: int = 2000, seed: Optional[int] = 7) -> float:
    """
    Average pairwise distance correlation across columns.
    If T > max_T, downsample to preserve performance/memory.
    """
    T, N = arr.shape
    if T > max_T:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(T, size=max_T, replace=False))
        arr = arr[idx]
        T = max_T
    arr = (arr - arr.mean(axis=0)) / (arr.std(axis=0, ddof=1) + 1e-12)
    total = 0.0
    cnt = 0
    for i in range(N):
        xi = arr[:, i]
        for j in range(i + 1, N):
            total += _distance_correlation_1d(xi, arr[:, j])
            cnt += 1
    return float(total / cnt) if cnt else 0.0

def composite_correlation_measures(X,
                                   weights: Optional[np.ndarray] = None,
                                   avg_abs: bool = False,
                                   dcor_max_T: int = 2000,
                                   dcor_seed: Optional[int] = 7) -> Dict[str, Any]:
    """
    Compute composite 'group correlation' measures from returns.
    """
    arr = _to_numpy_2d(X)
    T, N = arr.shape
    if N < 2:
        raise ValueError("Need at least 2 assets (columns).")
    R = _corr_matrix(arr)
    tril = np.tril_indices(N, k=-1)
    avg_pair = float((np.abs(R) if avg_abs else R)[tril].mean())
    evals = np.linalg.eigvalsh((R + R.T) * 0.5)
    lam1 = float(evals[-1])
    eigen_corr = float((lam1 - 1.0) / (N - 1.0))
    sigmas = np.sqrt(np.diag(np.cov(arr, rowvar=False, ddof=1)))
    if weights is None:
        w = np.full(N, 1.0 / N)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != N:
            raise ValueError("weights length must match number of assets (columns).")
        s = w.sum()
        if not np.isclose(s, 1.0):
            w = w / (s if s != 0 else 1.0)
    cov = np.cov(arr, rowvar=False, ddof=1)
    port_vol = float(np.sqrt(w @ cov @ w))
    wa_vol = float(np.sum(np.abs(w) * sigmas))
    diversification_ratio = float(wa_vol / (port_vol + 1e-16))
    avg_pair_signed = float(R[tril].mean())
    effective_bets = float(N / (1.0 + (N - 1.0) * avg_pair_signed))
    detR = float(np.linalg.det(R))
    gv_root = float(detR ** (1.0 / N)) if detR > 0 else 0.0
    R2_trace = float(np.sum(evals**2))
    fro2 = float((R * R).sum())
    rv = float(R2_trace / (fro2 + 1e-16))
    avg_dcor = _avg_distance_correlation(arr, max_T=dcor_max_T, seed=dcor_seed)
    return {
        "T": int(T),
        "N": int(N),
        "avg_pairwise_corr": avg_pair,
        "eigen_corr": eigen_corr,
        "diversification_ratio": diversification_ratio,
        "effective_bets": effective_bets,
        "generalized_variance": detR,
        "generalized_variance_root": gv_root,
        "rv_coefficient": rv,
        "avg_distance_correlation": avg_dcor,
    }
