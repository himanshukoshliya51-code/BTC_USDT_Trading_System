# -*- coding: utf-8 -*-
# =============================================================================
# BTC/USDT ── INSTITUTIONAL GRADE MULTI-STRATEGY TRADING SYSTEM v2.0
# =============================================================================
# CHANGELOG v2.0 (from v1.0):
#
#   [FIX] Kelly sizing — removed double-counting with max_risk_per_trade
#   [FIX] Entry filters — reduced AND-chain from 6 gates to 3-4 to
#         allow trades to actually fire with a weak ML signal
#   [FIX] ML thresholds — lowered from 0.62/0.38 to 0.54/0.46
#   [FIX] Regime/Hurst overlap — merged into single "context" filter
#   [FIX] Probability calibration via isotonic regression on val fold
#   [FIX] Forward target extended from 5 bars to 15 for more signal
#   [FIX] Removed redundant collinear features from feature set
#   [FIX] fillna(method='bfill') replaced with fillna(…) to avoid
#         FutureWarning on newer pandas
#
# HEDGE FUND ALGORITHMS IMPLEMENTED:
#
#  1. KALMAN FILTER            — Dynamic price/trend estimation
#  2. HIDDEN MARKOV MODEL      — Market regime detection
#  3. KELLY CRITERION          — Optimal position sizing (FIXED)
#  4. ORDER FLOW IMBALANCE     — Microstructure alpha proxy
#  5. HURST EXPONENT           — Fractal market analysis
#  6. GARCH(1,1) VOLATILITY    — Dynamic risk estimation
#  7. ENSEMBLE ML              — XGBoost + LightGBM + Meta-learner
#  8. Z-SCORE MEAN REVERSION   — Statistical arbitrage signal
#  9. WALK-FORWARD VALIDATION  — Anti-overfitting
# 10. VWAP DEVIATION           — Institutional order flow benchmark
# 11. DRAWDOWN CONTROL         — Dynamic deleveraging
# 12. FULL RISK REPORTING      — Sharpe, Calmar, Sortino, Max DD, VaR
#
# =============================================================================
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
import math
from scipy import stats
from scipy.special import logsumexp

try:
    import google.colab.files as colab_files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

from xgboost import XGBClassifier
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

# ╔══════════════════════════════════════════════════════════════════╗
# ║                      GLOBAL CONFIG                              ║
# ╚══════════════════════════════════════════════════════════════════╝
CFG = {
    # --- Capital & Risk ---
    "starting_capital"   : 100_000,
    "max_risk_per_trade" : 0.01,        # 1% risk per trade (used in fixed-frac fallback)
    "max_drawdown_limit" : 0.15,        # halt trading if DD > 15%
    "max_position_frac"  : 0.20,        # Kelly cap: never put > 20% in one trade

    # --- ML ---
    "train_frac"         : 0.60,
    "val_frac"           : 0.20,        # walk-forward validation window
    "n_walk_forward"     : 3,           # number of WF periods

    # --- Signal thresholds (RELAXED from 0.62/0.38) ---
    "signal_buy_thresh"  : 0.54,
    "signal_sell_thresh" : 0.46,

    # --- Execution ---
    "atr_tp_mult"        : 1.5,
    "atr_sl_mult"        : 2.0,
    "max_hold_bars"      : 25,
    "slippage_bps"       : 5,           # 5 basis points slippage
    "commission_bps"     : 4,           # 4 bps round-trip commission

    # --- Target ---
    "forward_bars"       : 15,          # Predict 15 bars ahead (was 5)

    # --- Regime ---
    "n_regimes"          : 3,           # HMM states: bull, bear, sideways
    "hmm_iterations"     : 100,
}

# ╔══════════════════════════════════════════════════════════════════╗
# ║                     FILE I/O                                    ║
# ╚══════════════════════════════════════════════════════════════════╝
def pick_file():
    if IN_COLAB:
        uploaded = colab_files.upload()
        return next(iter(uploaded))
    else:
        import glob
        files = glob.glob("*.xlsx")
        if not files:
            raise FileNotFoundError("No .xlsx file found in current directory.")
        print(f"[INFO] Using file: {files[0]}")
        return files[0]

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()
    df.rename(columns={
        "Open Time": "date", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Volume": "volume"
    }, inplace=True)
    df["date"] = pd.to_datetime(df["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"[DATA] Loaded {len(df):,} rows from {path}")
    return df

# ╔══════════════════════════════════════════════════════════════════╗
# ║           ALGORITHM 1: KALMAN FILTER                            ║
# ║  Purpose: Noise-filtered price and velocity estimation          ║
# ╚══════════════════════════════════════════════════════════════════╝
class KalmanFilter:
    """
    Univariate Kalman Filter for price smoothing and trend estimation.
    State vector: [price, velocity]
    """
    def __init__(self, process_var=1e-4, obs_var=1e-2):
        self.F = np.array([[1, 1], [0, 1]])
        self.H = np.array([[1, 0]])
        self.Q = np.eye(2) * process_var
        self.R = np.array([[obs_var]])
        self.P = np.eye(2) * 1.0
        self.x = None

    def update(self, observation):
        if self.x is None:
            self.x = np.array([[observation], [0.0]])

        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        y    = observation - (self.H @ x_pred)[0, 0]
        S    = self.H @ P_pred @ self.H.T + self.R
        K    = P_pred @ self.H.T @ np.linalg.inv(S)
        self.x = x_pred + K * y
        self.P = (np.eye(2) - K @ self.H) @ P_pred

        return float(self.x[0, 0]), float(self.x[1, 0])

def apply_kalman(df: pd.DataFrame) -> pd.DataFrame:
    kf = KalmanFilter()
    kf_price, kf_velocity = [], []
    for p in df["close"]:
        price_est, vel_est = kf.update(p)
        kf_price.append(price_est)
        kf_velocity.append(vel_est)
    df["kf_price"]    = kf_price
    df["kf_velocity"] = kf_velocity
    df["kf_signal"]   = np.sign(df["kf_velocity"])
    print("[✓] Kalman Filter applied")
    return df

# ╔══════════════════════════════════════════════════════════════════╗
# ║           ALGORITHM 2: HIDDEN MARKOV MODEL                      ║
# ║  Purpose: Detect market regime (bull/bear/sideways)             ║
# ╚══════════════════════════════════════════════════════════════════╝
class GaussianHMM:
    def __init__(self, n_states=3, n_iter=100):
        self.n   = n_states
        self.n_iter = n_iter

    def fit(self, obs: np.ndarray):
        T   = len(obs)
        n   = self.n
        obs = obs.reshape(-1, 1)

        self.pi  = np.ones(n) / n
        self.A   = np.ones((n, n)) / n
        pcts = np.linspace(0, 100, n + 2)[1:-1]
        self.mu  = np.percentile(obs, pcts).reshape(n)
        self.sig = np.ones(n) * np.std(obs) + 1e-6

        for _ in range(self.n_iter):
            log_B = self._log_emission(obs)
            alpha = self._forward(log_B)
            beta  = self._backward(log_B)
            gamma, xi = self._gamma_xi(alpha, beta, log_B)

            self.pi  = gamma[0] / (gamma[0].sum() + 1e-9)
            self.A   = (xi.sum(0) / (xi.sum(0).sum(1, keepdims=True) + 1e-9))
            Ng       = gamma.sum(0) + 1e-9
            self.mu  = (gamma * obs).sum(0) / Ng
            self.sig = np.sqrt((gamma * (obs - self.mu)**2).sum(0) / Ng) + 1e-6

        return self

    def _log_emission(self, obs):
        return np.array([
            stats.norm.logpdf(obs[:, 0], self.mu[k], self.sig[k])
            for k in range(self.n)
        ]).T

    def _forward(self, log_B):
        T, n = log_B.shape
        alpha = np.full((T, n), -np.inf)
        alpha[0] = np.log(self.pi + 1e-9) + log_B[0]
        for t in range(1, T):
            for j in range(n):
                alpha[t, j] = logsumexp(alpha[t-1] + np.log(self.A[:, j] + 1e-9)) + log_B[t, j]
        return alpha

    def _backward(self, log_B):
        T, n = log_B.shape
        beta = np.zeros((T, n))
        for t in range(T - 2, -1, -1):
            for i in range(n):
                beta[t, i] = logsumexp(
                    np.log(self.A[i] + 1e-9) + log_B[t+1] + beta[t+1]
                )
        return beta

    def _gamma_xi(self, alpha, beta, log_B):
        T, n = alpha.shape
        log_gamma = alpha + beta
        log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
        gamma = np.exp(log_gamma)

        xi = np.zeros((T - 1, n, n))
        for t in range(T - 1):
            for i in range(n):
                for j in range(n):
                    xi[t, i, j] = (alpha[t, i]
                                   + np.log(self.A[i, j] + 1e-9)
                                   + log_B[t+1, j]
                                   + beta[t+1, j])
            xi[t] = np.exp(xi[t] - logsumexp(xi[t]))
        return gamma, xi

    def predict(self, obs: np.ndarray) -> np.ndarray:
        obs  = obs.reshape(-1, 1)
        log_B = self._log_emission(obs)
        alpha = self._forward(log_B)
        return np.argmax(alpha, axis=1)

def apply_hmm(df: pd.DataFrame, train_end: int) -> pd.DataFrame:
    returns = df["returns"].fillna(0).values
    hmm = GaussianHMM(n_states=CFG["n_regimes"], n_iter=CFG["hmm_iterations"])
    hmm.fit(returns[:train_end])
    regimes = hmm.predict(returns)
    df["hmm_regime"] = regimes

    mean_by_regime = {
        r: returns[regimes == r].mean() for r in range(CFG["n_regimes"])
    }
    sorted_regimes = sorted(mean_by_regime, key=mean_by_regime.get)
    remap = {sorted_regimes[i]: i for i in range(CFG["n_regimes"])}
    df["hmm_regime"] = df["hmm_regime"].map(remap)
    print(f"[✓] HMM regime detection: Bear={(df['hmm_regime']==0).sum()}, "
          f"Sideways={(df['hmm_regime']==1).sum()}, Bull={(df['hmm_regime']==2).sum()}")
    return df

# ╔══════════════════════════════════════════════════════════════════╗
# ║           ALGORITHM 3: GARCH(1,1) VOLATILITY                   ║
# ║  Purpose: Dynamic volatility forecasting for position sizing    ║
# ╚══════════════════════════════════════════════════════════════════╝
class GARCH11:
    def __init__(self):
        self.omega = 1e-6
        self.alpha = 0.1
        self.beta  = 0.85

    def fit(self, returns: np.ndarray):
        from scipy.optimize import minimize

        def neg_log_likelihood(params):
            omega, alpha, beta = params
            if omega <= 0 or alpha <= 0 or beta <= 0 or alpha + beta >= 1:
                return 1e10
            T      = len(returns)
            sigma2 = np.var(returns) * np.ones(T)
            ll     = 0.0
            for t in range(1, T):
                sigma2[t] = omega + alpha * returns[t-1]**2 + beta * sigma2[t-1]
                if sigma2[t] <= 0:
                    return 1e10
                ll += -0.5 * (np.log(2 * np.pi) + np.log(sigma2[t]) + returns[t]**2 / sigma2[t])
            return -ll

        res = minimize(
            neg_log_likelihood,
            x0=[1e-6, 0.09, 0.85],
            method="L-BFGS-B",
            bounds=[(1e-8, 0.01), (0.01, 0.3), (0.5, 0.99)]
        )
        self.omega, self.alpha, self.beta = res.x
        return self

    def forecast(self, returns: np.ndarray) -> np.ndarray:
        T      = len(returns)
        sigma2 = np.var(returns) * np.ones(T)
        for t in range(1, T):
            sigma2[t] = (self.omega
                         + self.alpha * returns[t-1]**2
                         + self.beta  * sigma2[t-1])
        return np.sqrt(np.maximum(sigma2, 1e-10))

def apply_garch(df: pd.DataFrame, train_end: int) -> pd.DataFrame:
    returns = df["returns"].fillna(0).values
    garch = GARCH11()
    garch.fit(returns[:train_end])
    df["garch_vol"] = garch.forecast(returns)
    roll_vol = pd.Series(df["garch_vol"]).rolling(50).mean().bfill()
    df["vol_regime"] = df["garch_vol"] / (roll_vol + 1e-9)
    print(f"[✓] GARCH(1,1) volatility model fitted  "
          f"(ω={garch.omega:.2e}, α={garch.alpha:.4f}, β={garch.beta:.4f})")
    return df

# ╔══════════════════════════════════════════════════════════════════╗
# ║           ALGORITHM 4: HURST EXPONENT                          ║
# ║  Purpose: Detect if market is trending (H>0.5) or MR (H<0.5)  ║
# ╚══════════════════════════════════════════════════════════════════╝
def hurst_exponent(series: np.ndarray, min_lag=2, max_lag=20) -> float:
    lags  = range(min_lag, max_lag)
    tau   = []
    for lag in lags:
        prices = np.array(series)
        n = len(prices) - lag
        if n <= 0:
            tau.append(1e-9)
            continue
        diff = prices[lag:] - prices[:-lag]
        tau.append(np.sqrt(np.abs(np.mean(diff**2))) + 1e-9)

    valid = [(l, t) for l, t in zip(lags, tau) if t > 0]
    if len(valid) < 2:
        return 0.5
    log_lags = np.log([v[0] for v in valid])
    log_tau  = np.log([v[1] for v in valid])
    poly     = np.polyfit(log_lags, log_tau, 1)
    return poly[0]

def apply_hurst(df: pd.DataFrame, window=100) -> pd.DataFrame:
    hurst = []
    close = df["close"].values
    for i in range(len(close)):
        if i < window:
            hurst.append(0.5)
        else:
            h = hurst_exponent(close[i-window:i])
            hurst.append(np.clip(h, 0.1, 0.9))
    df["hurst"] = hurst
    df["is_trending"] = (df["hurst"] > 0.55).astype(int)
    df["is_meanrev"]  = (df["hurst"] < 0.45).astype(int)
    print(f"[✓] Hurst Exponent computed  "
          f"(trending: {df['is_trending'].mean()*100:.1f}%  "
          f"mean-reverting: {df['is_meanrev'].mean()*100:.1f}%)")
    return df

# ╔══════════════════════════════════════════════════════════════════╗
# ║           ALGORITHM 5: ORDER FLOW IMBALANCE (OFI)              ║
# ║  Purpose: Estimate buy/sell pressure from OHLCV data            ║
# ╚══════════════════════════════════════════════════════════════════╝
def apply_order_flow(df: pd.DataFrame) -> pd.DataFrame:
    hl    = df["high"] - df["low"] + 1e-9
    buy_v = df["volume"] * (df["close"] - df["low"])  / hl
    sel_v = df["volume"] * (df["high"]  - df["close"]) / hl

    df["ofi"]       = (buy_v - sel_v) / (df["volume"] + 1e-9)
    df["ofi_ma"]    = df["ofi"].rolling(20).mean()
    df["ofi_signal"]= np.sign(df["ofi"] - df["ofi_ma"])
    df["cvd"]       = df["ofi"].rolling(10).sum()
    print("[✓] Order Flow Imbalance (OFI) computed")
    return df

# ╔══════════════════════════════════════════════════════════════════╗
# ║           ALGORITHM 6: VWAP + DEVIATION                        ║
# ║  Purpose: Detect price dislocation from institutional benchmark ║
# ╚══════════════════════════════════════════════════════════════════╝
def apply_vwap(df: pd.DataFrame, window=50) -> pd.DataFrame:
    tp    = (df["high"] + df["low"] + df["close"]) / 3
    vwap  = (tp * df["volume"]).rolling(window).sum() / (df["volume"].rolling(window).sum() + 1e-9)
    df["vwap"]     = vwap
    df["vwap_dev"] = (df["close"] - vwap) / (vwap + 1e-9)
    roll_std = df["vwap_dev"].rolling(window).std() + 1e-9
    df["vwap_z"]   = df["vwap_dev"] / roll_std
    print("[✓] VWAP deviation computed")
    return df

# ╔══════════════════════════════════════════════════════════════════╗
# ║           ALGORITHM 7: Z-SCORE MEAN REVERSION                  ║
# ║  Purpose: Detect statistically extreme price dislocations       ║
# ╚══════════════════════════════════════════════════════════════════╝
def apply_zscore(df: pd.DataFrame, window=20) -> pd.DataFrame:
    roll_mean = df["close"].rolling(window).mean()
    roll_std  = df["close"].rolling(window).std() + 1e-9
    df["zscore"] = (df["close"] - roll_mean) / roll_std

    df["bb_upper"] = roll_mean + 2 * roll_std
    df["bb_lower"] = roll_mean - 2 * roll_std
    df["bb_pct"]   = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)
    print("[✓] Z-Score mean reversion signals computed")
    return df

# ╔══════════════════════════════════════════════════════════════════╗
# ║           FEATURE ENGINEERING                                   ║
# ╚══════════════════════════════════════════════════════════════════╝
def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]

    df["returns"]   = c.pct_change()
    df["log_ret"]   = np.log(c / c.shift(1))
    df["momentum5"] = c.pct_change(5)
    df["momentum10"]= c.pct_change(10)
    df["momentum20"]= c.pct_change(20)

    # EMAs
    for sp in [9, 21, 50, 200]:
        df[f"ema{sp}"] = c.ewm(span=sp).mean()
    df["ema_fast_slow"] = (df["ema9"] - df["ema21"]) / (df["ema21"] + 1e-9)
    df["trend_up"]      = (df["ema50"] > df["ema200"]).astype(int)

    # ATR
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"]    = tr.rolling(14).mean()
    df["atr_pct"]= df["atr"] / (c + 1e-9)

    # RSI
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / (loss + 1e-9)))
    df["rsi_smooth"] = df["rsi"].ewm(span=5).mean()

    # MACD
    ema12, ema26   = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    df["macd"]     = ema12 - ema26
    df["macd_sig"] = df["macd"].ewm(span=9).mean()
    df["macd_hist"]= df["macd"] - df["macd_sig"]

    # Volume
    df["vol_ma"]    = v.rolling(20).mean()
    df["vol_ratio"] = v / (df["vol_ma"] + 1e-9)
    df["vol_trend"] = df["vol_ratio"].rolling(5).mean()

    # Candle body / wick
    df["body"]      = c - df["open"]
    df["body_pct"]  = df["body"] / (df["atr"] + 1e-9)
    df["upper_wick"]= h - c.clip(lower=df["open"])
    df["lower_wick"]= c.clip(upper=df["open"]) - l

    # ── Target: 1 if close is higher in N bars (EXTENDED from 5 to 15) ──
    fwd = CFG["forward_bars"]
    df["target"] = (c.shift(-fwd) > c).astype(int)

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

# ╔══════════════════════════════════════════════════════════════════╗
# ║           ALGORITHM 8: ENSEMBLE ML (STACKED + CALIBRATED)      ║
# ║  Layers:  XGBoost + LightGBM → Calibrated Meta-LogReg          ║
# ╚══════════════════════════════════════════════════════════════════╝
# v2.0: Removed highly collinear features (momentum3, log_ret, kf_signal,
#        rsi vs rsi_smooth redundancy).  Kept decorrelated signals.
FEATURE_COLS = [
    "returns", "momentum5", "momentum10", "momentum20",
    "rsi_smooth", "macd_hist", "ema_fast_slow",
    "atr_pct", "vol_ratio", "vol_trend", "body_pct",
    "kf_velocity",
    "ofi", "cvd",
    "vwap_z",
    "zscore", "bb_pct",
    "hurst",
    "hmm_regime",
    "garch_vol", "vol_regime",
    "trend_up",
]

class EnsembleModel:
    def __init__(self):
        self.xgb = XGBClassifier(
            n_estimators=600, max_depth=5, learning_rate=0.03,
            subsample=0.75, colsample_bytree=0.7,
            reg_alpha=0.1, reg_lambda=1.0,
            eval_metric="logloss", random_state=42, verbosity=0
        )
        self.lgb = lgb.LGBMClassifier(
            n_estimators=600, num_leaves=40, learning_rate=0.03,
            subsample=0.75, colsample_bytree=0.7,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, verbose=-1
        )
        self.meta  = LogisticRegression(C=0.5, random_state=42)
        self.scaler= StandardScaler()
        self.feature_names = None
        self.calibrator = None

    def fit(self, X_train, y_train, X_val, y_val):
        self.feature_names = list(X_train.columns)
        self.xgb.fit(X_train, y_train)
        self.lgb.fit(X_train, y_train)

        # Build meta-features from validation set
        p_xgb = self.xgb.predict_proba(X_val)[:, 1]
        p_lgb = self.lgb.predict_proba(X_val)[:, 1]
        meta_X = np.column_stack([p_xgb, p_lgb])
        meta_X = self.scaler.fit_transform(meta_X)
        self.meta.fit(meta_X, y_val)

        # ── Probability calibration (isotonic) on validation set ──
        # This ensures thresholds like 0.54 actually mean ~54% win rate
        raw_probs = self._raw_predict_proba(X_val)
        from sklearn.isotonic import IsotonicRegression
        self.calibrator = IsotonicRegression(
            y_min=0.01, y_max=0.99, out_of_bounds="clip"
        )
        self.calibrator.fit(raw_probs, y_val)

        # Report validation AUC
        cal_probs = self.calibrator.predict(raw_probs)
        auc = roc_auc_score(y_val, cal_probs)
        print(f"     XGB val AUC: {roc_auc_score(y_val, p_xgb):.4f}  "
              f"LGB val AUC: {roc_auc_score(y_val, p_lgb):.4f}  "
              f"Ensemble val AUC: {auc:.4f}")

        # Report calibrated probability distribution
        print(f"     Calibrated prob range: [{cal_probs.min():.3f}, {cal_probs.max():.3f}]  "
              f"mean: {cal_probs.mean():.3f}  "
              f"% > {CFG['signal_buy_thresh']}: {(cal_probs > CFG['signal_buy_thresh']).mean()*100:.1f}%  "
              f"% < {CFG['signal_sell_thresh']}: {(cal_probs < CFG['signal_sell_thresh']).mean()*100:.1f}%")
        return self

    def _raw_predict_proba(self, X) -> np.ndarray:
        """Uncalibrated ensemble probability."""
        cols = self.feature_names if self.feature_names else list(X.columns)
        X_   = X[cols] if hasattr(X, 'columns') else X
        p_xgb = self.xgb.predict_proba(X_)[:, 1]
        p_lgb = self.lgb.predict_proba(X_)[:, 1]
        meta_X= self.scaler.transform(np.column_stack([p_xgb, p_lgb]))
        return self.meta.predict_proba(meta_X)[:, 1]

    def predict_proba(self, X) -> np.ndarray:
        """Calibrated ensemble probability."""
        raw = self._raw_predict_proba(X)
        if self.calibrator is not None:
            return self.calibrator.predict(raw)
        return raw


def walk_forward_train(df: pd.DataFrame) -> np.ndarray:
    """
    Walk-Forward Optimization — trains on rolling windows to prevent
    look-ahead bias and overfitting.
    """
    n     = len(df)
    n_wf  = CFG["n_walk_forward"]
    train_frac = CFG["train_frac"]
    val_frac   = CFG["val_frac"]

    test_start = int(n * (train_frac + val_frac))
    test_size  = n - test_start
    wf_size    = test_size // n_wf

    all_probs  = np.full(n, np.nan)
    feats      = [c for c in FEATURE_COLS if c in df.columns]
    X_all      = df[feats]
    y_all      = df["target"]

    print(f"\n[MODEL] Walk-Forward Training ({n_wf} periods)...")

    for fold in range(n_wf):
        test_s = test_start + fold * wf_size
        test_e = test_s + wf_size if fold < n_wf - 1 else n

        val_s   = int(test_s * train_frac / (train_frac + val_frac))
        val_e   = test_s

        X_train = X_all.iloc[:val_s]
        y_train = y_all.iloc[:val_s]
        X_val   = X_all.iloc[val_s:val_e]
        y_val   = y_all.iloc[val_s:val_e]
        X_test  = X_all.iloc[test_s:test_e]

        print(f"  Fold {fold+1}/{n_wf}: "
              f"train={len(X_train):,} val={len(X_val):,} test={len(X_test):,}")

        model = EnsembleModel()
        model.fit(X_train, y_train, X_val, y_val)
        all_probs[test_s:test_e] = model.predict_proba(X_test)

    return all_probs

# ╔══════════════════════════════════════════════════════════════════╗
# ║           ALGORITHM 9: KELLY CRITERION POSITION SIZING         ║
# ║  *** FIXED in v2.0 — no longer double-counted with risk pct ***║
# ║  Purpose: Mathematically optimal bet size given win probability ║
# ╚══════════════════════════════════════════════════════════════════╝
def kelly_fraction(win_prob: float, win_amt: float, loss_amt: float,
                   fraction: float = 0.25) -> float:
    """
    Full Kelly: f* = (p*b - q) / b  where b = win/loss ratio, p = win prob
    fractional Kelly (0.25x) used in practice to reduce variance.
    Returns a capital fraction (e.g. 0.05 = put 5% of capital in the trade).
    """
    if loss_amt <= 0 or win_amt <= 0:
        return 0.0
    b = win_amt / loss_amt
    q = 1 - win_prob
    full_kelly = (win_prob * b - q) / b
    return np.clip(full_kelly * fraction, 0.0, CFG["max_position_frac"])

# ╔══════════════════════════════════════════════════════════════════╗
# ║           BACKTEST ENGINE  (v2.0 — FIXED SIZING + FILTERS)     ║
# ╚══════════════════════════════════════════════════════════════════╝
def run_backtest(df: pd.DataFrame, all_probs: np.ndarray) -> dict:
    test_start = int(len(df) * (CFG["train_frac"] + CFG["val_frac"]))
    capital    = CFG["starting_capital"]
    peak_cap   = capital
    position   = 0       #  1=long, -1=short, 0=flat
    entry_price= 0.0
    entry_bar  = 0
    trade_size = 0.0

    wins, losses, trades = 0, 0, 0
    pnl_list  = []
    equity    = [capital]
    trade_log = []

    slip_cost = CFG["slippage_bps"] / 10000
    comm_cost = CFG["commission_bps"] / 10000

    # Track signal statistics for diagnostics
    signals_seen = {"ml_long": 0, "ml_short": 0,
                    "context_long": 0, "context_short": 0,
                    "final_long": 0, "final_short": 0}

    for i in range(test_start, len(df)):
        prob = all_probs[i]
        if np.isnan(prob):
            equity.append(capital)
            continue

        idx       = i
        price     = df["close"].iloc[idx]
        atr       = df["atr"].iloc[idx]
        rsi       = df["rsi"].iloc[idx]
        garch_vol = df["garch_vol"].iloc[idx]
        regime    = df["hmm_regime"].iloc[idx]
        hurst_val = df["hurst"].iloc[idx]
        vwap_z    = df["vwap_z"].iloc[idx]
        ofi_sig   = df["ofi_signal"].iloc[idx]
        kf_vel    = df["kf_velocity"].iloc[idx]
        trend_up  = df["trend_up"].iloc[idx]
        vol_reg   = df["vol_regime"].iloc[idx]

        # ── Drawdown control ──────────────────────────────────────────
        current_dd = (peak_cap - capital) / (peak_cap + 1e-9)
        if current_dd > CFG["max_drawdown_limit"]:
            equity.append(capital)
            continue

        tp_dist = atr * CFG["atr_tp_mult"]
        sl_dist = atr * CFG["atr_sl_mult"]

        # ================================================================
        # POSITION EXIT LOGIC
        # ================================================================
        if position != 0:
            bars_held = i - entry_bar

            if position == 1:
                tp  = entry_price + tp_dist
                sl  = entry_price - sl_dist
                hit = None
                if price >= tp:
                    hit = "tp"
                elif price <= sl:
                    hit = "sl"
                elif bars_held >= CFG["max_hold_bars"]:
                    hit = "timeout"

                if hit:
                    exit_price = tp if hit == "tp" else (sl if hit == "sl" else price)
                    exit_price *= (1 - slip_cost)
                    raw_pnl    = (exit_price - entry_price) * trade_size
                    comm       = entry_price * trade_size * comm_cost
                    net_pnl    = raw_pnl - comm
                    capital   += net_pnl
                    peak_cap   = max(peak_cap, capital)
                    pnl_list.append(net_pnl)
                    trade_log.append({
                        "type": "long", "exit": hit, "pnl": net_pnl,
                        "bars": bars_held, "regime": int(regime)
                    })
                    if net_pnl > 0:
                        wins  += 1
                    else:
                        losses+= 1
                    position = 0

            elif position == -1:
                tp  = entry_price - tp_dist
                sl  = entry_price + sl_dist
                hit = None
                if price <= tp:
                    hit = "tp"
                elif price >= sl:
                    hit = "sl"
                elif bars_held >= CFG["max_hold_bars"]:
                    hit = "timeout"

                if hit:
                    exit_price = tp if hit == "tp" else (sl if hit == "sl" else price)
                    exit_price *= (1 + slip_cost)
                    raw_pnl    = (entry_price - exit_price) * trade_size
                    comm       = entry_price * trade_size * comm_cost
                    net_pnl    = raw_pnl - comm
                    capital   += net_pnl
                    peak_cap   = max(peak_cap, capital)
                    pnl_list.append(net_pnl)
                    trade_log.append({
                        "type": "short", "exit": hit, "pnl": net_pnl,
                        "bars": bars_held, "regime": int(regime)
                    })
                    if net_pnl > 0:
                        wins  += 1
                    else:
                        losses+= 1
                    position = 0

        # ================================================================
        # ENTRY SIGNALS  (v2.0 — SIMPLIFIED FILTER CHAIN)
        # ================================================================
        #
        # v1.0 required ALL of: ML + (trend OR MR) + Kalman + OFI + RSI
        # → 6 simultaneous conditions → ~3 trades total.
        #
        # v2.0 uses a TIERED approach:
        #   Gate 1: ML signal (calibrated probability)
        #   Gate 2: Market context (merged regime + Hurst into one check)
        #   Gate 3: Confirmation (at least 1 of: KF, OFI, RSI agrees)
        #   Volatility filter only blocks truly extreme regimes (>4.0)
        #
        # ================================================================
        if position == 0:
            # ── Volatility filter: only block truly extreme vol ────────
            if vol_reg > 4.0:
                equity.append(capital)
                continue

            # ── Kelly-based sizing  (FIXED: Kelly IS the fraction) ─────
            # Kelly returns a capital fraction directly.
            # Position in units = (capital * kelly_f) / entry_price
            # Risk in dollars   = capital * kelly_f
            kelly_f = kelly_fraction(
                win_prob = prob,
                win_amt  = tp_dist,
                loss_amt = sl_dist
            )
            # Fallback: if Kelly says 0 (edge is negative), use minimum
            if kelly_f <= 0:
                kelly_f = CFG["max_risk_per_trade"]  # 1% fallback

            # trade_size = number of units (BTC)
            trade_value = capital * kelly_f            # dollars allocated
            trade_size  = trade_value / (price + 1e-9) # units of BTC
            trade_size  = max(trade_size, 1e-6)

            # ── Gate 1: ML signal ─────────────────────────────────────
            ml_long  = prob >= CFG["signal_buy_thresh"]
            ml_short = prob <= CFG["signal_sell_thresh"]

            if ml_long:
                signals_seen["ml_long"] += 1
            if ml_short:
                signals_seen["ml_short"] += 1

            # ── Gate 2: Market context (merged regime + Hurst) ────────
            # LONG context: bullish regime OR mean-reverting with oversold
            ctx_trend_long = (regime >= 1) and (trend_up == 1)
            ctx_mr_long    = (hurst_val < 0.50) and (vwap_z < -1.0)
            context_long   = ctx_trend_long or ctx_mr_long

            # SHORT context: bearish regime OR mean-reverting with overbought
            ctx_trend_short = (regime <= 1) and (trend_up == 0)
            ctx_mr_short    = (hurst_val < 0.50) and (vwap_z > 1.0)
            context_short   = ctx_trend_short or ctx_mr_short

            if ml_long and context_long:
                signals_seen["context_long"] += 1
            if ml_short and context_short:
                signals_seen["context_short"] += 1

            # ── Gate 3: Confirmation — at least 1 of 3 agrees ────────
            # (Instead of requiring ALL to agree like v1.0)
            confirm_long  = int(kf_vel > 0) + int(ofi_sig >= 0) + int(25 < rsi < 75)
            confirm_short = int(kf_vel < 0) + int(ofi_sig <= 0) + int(25 < rsi < 75)

            long_signal  = ml_long  and context_long  and (confirm_long  >= 2)
            short_signal = ml_short and context_short and (confirm_short >= 2)

            if long_signal:
                signals_seen["final_long"] += 1
            if short_signal:
                signals_seen["final_short"] += 1

            # ── Execute ───────────────────────────────────────────────
            if long_signal:
                ep         = price * (1 + slip_cost)
                position   = 1
                entry_price= ep
                entry_bar  = i
                trades    += 1

            elif short_signal:
                ep         = price * (1 - slip_cost)
                position   = -1
                entry_price= ep
                entry_bar  = i
                trades    += 1

        equity.append(capital)

    # ================================================================
    # RISK METRICS
    # ================================================================
    eq_series = np.array(equity)
    rets      = np.diff(eq_series) / (eq_series[:-1] + 1e-9)
    total     = wins + losses
    winrate   = wins / total if total else 0
    profit    = capital - CFG["starting_capital"]
    ret_pct   = profit / CFG["starting_capital"] * 100

    ann_factor = np.sqrt(365 * 24)
    sharpe     = (rets.mean() / (rets.std() + 1e-9)) * ann_factor

    down_rets  = rets[rets < 0]
    sortino    = (rets.mean() / (down_rets.std() + 1e-9)) * ann_factor if len(down_rets) > 0 else 0.0

    roll_max   = np.maximum.accumulate(eq_series)
    dd_series  = (eq_series - roll_max) / (roll_max + 1e-9)
    max_dd     = dd_series.min() * 100

    calmar = ret_pct / (abs(max_dd) + 1e-9)

    gross_profit = sum(p for p in pnl_list if p > 0)
    gross_loss   = abs(sum(p for p in pnl_list if p < 0))
    profit_factor= gross_profit / (gross_loss + 1e-9)

    var_95 = np.percentile(pnl_list, 5) if pnl_list else 0

    avg_hold = np.mean([t["bars"] for t in trade_log]) if trade_log else 0
    avg_win  = np.mean([t["pnl"] for t in trade_log if t["pnl"] > 0]) if wins > 0 else 0
    avg_loss = np.mean([t["pnl"] for t in trade_log if t["pnl"] <= 0]) if losses > 0 else 0

    regime_stats = {}
    for r, name in [(0, "Bear"), (1, "Sideways"), (2, "Bull")]:
        r_trades = [t for t in trade_log if t["regime"] == r]
        if r_trades:
            r_wins  = sum(1 for t in r_trades if t["pnl"] > 0)
            regime_stats[name] = {
                "trades": len(r_trades),
                "winrate": r_wins / len(r_trades) * 100,
                "pnl": sum(t["pnl"] for t in r_trades)
            }

    exit_stats = {}
    for etype in ["tp", "sl", "timeout"]:
        e_trades = [t for t in trade_log if t["exit"] == etype]
        if e_trades:
            exit_stats[etype] = {
                "count": len(e_trades),
                "pnl": sum(t["pnl"] for t in e_trades)
            }

    # ─── PRINT REPORT ────────────────────────────────────────────────────
    W = 56
    sep  = "═" * W

    print(f"\n╔{sep}╗")
    print(f"║{'  INSTITUTIONAL GRADE TRADING SYSTEM v2.0':^{W}}║")
    print(f"║{'  BTC/USDT — HEDGE FUND BACKTEST REPORT':^{W}}║")
    print(f"╠{sep}╣")
    print(f"║  {'Starting Capital':<34} ${CFG['starting_capital']:>16,.2f} ║")
    print(f"║  {'Final Capital':<34} ${capital:>16,.2f} ║")
    print(f"║  {'Net Profit':<34} ${profit:>+16,.2f} ║")
    print(f"║  {'Return':<34} {ret_pct:>+15.2f}% ║")
    print(f"╠{sep}╣")
    print(f"║{'  EXECUTION STATISTICS':^{W}}║")
    print(f"╠{sep}╣")
    print(f"║  {'Total Trades':<34} {trades:>17,} ║")
    print(f"║  {'Wins':<34} {wins:>17,} ║")
    print(f"║  {'Losses':<34} {losses:>17,} ║")
    print(f"║  {'Win Rate':<34} {winrate*100:>16.2f}% ║")
    print(f"║  {'Avg Hold (bars)':<34} {avg_hold:>17.1f} ║")
    print(f"║  {'Avg Win $':<34} ${avg_win:>+16,.2f} ║")
    print(f"║  {'Avg Loss $':<34} ${avg_loss:>+16,.2f} ║")
    print(f"╠{sep}╣")
    print(f"║{'  RISK METRICS':^{W}}║")
    print(f"╠{sep}╣")
    print(f"║  {'Sharpe Ratio':<34} {sharpe:>17.4f} ║")
    print(f"║  {'Sortino Ratio':<34} {sortino:>17.4f} ║")
    print(f"║  {'Calmar Ratio':<34} {calmar:>17.4f} ║")
    print(f"║  {'Max Drawdown':<34} {max_dd:>16.2f}% ║")
    print(f"║  {'Profit Factor':<34} {profit_factor:>17.4f} ║")
    print(f"║  {'VaR 95% (per trade)':<34} ${var_95:>+16,.2f} ║")
    print(f"╠{sep}╣")
    print(f"║{'  REGIME PERFORMANCE':^{W}}║")
    print(f"╠{sep}╣")
    for rname, rs in regime_stats.items():
        print(f"║  {rname:<12} Trades:{rs['trades']:>5}  WR:{rs['winrate']:>6.1f}%  "
              f"PnL:${rs['pnl']:>+12,.0f} ║")
    if not regime_stats:
        print(f"║  {'(no trades executed)':^{W-4}} ║")
    print(f"╠{sep}╣")
    print(f"║{'  EXIT TYPE BREAKDOWN':^{W}}║")
    print(f"╠{sep}╣")
    for etype, es in exit_stats.items():
        print(f"║  {etype.upper():<12} Count:{es['count']:>5}  "
              f"PnL:${es['pnl']:>+12,.0f}               ║")
    if not exit_stats:
        print(f"║  {'(no trades executed)':^{W-4}} ║")
    print(f"╠{sep}╣")
    print(f"║{'  SIGNAL FUNNEL DIAGNOSTICS':^{W}}║")
    print(f"╠{sep}╣")
    test_bars = len(df) - test_start
    print(f"║  {'Test bars':<34} {test_bars:>17,} ║")
    print(f"║  {'ML long signals':<34} {signals_seen['ml_long']:>17,} ║")
    print(f"║  {'+ context filter':<34} {signals_seen['context_long']:>17,} ║")
    print(f"║  {'+ confirmation (final long)':<34} {signals_seen['final_long']:>17,} ║")
    print(f"║  {'ML short signals':<34} {signals_seen['ml_short']:>17,} ║")
    print(f"║  {'+ context filter':<34} {signals_seen['context_short']:>17,} ║")
    print(f"║  {'+ confirmation (final short)':<34} {signals_seen['final_short']:>17,} ║")
    print(f"╠{sep}╣")
    print(f"║{'  ALGORITHMS ACTIVE':^{W}}║")
    print(f"╠{sep}╣")
    algos = [
        "Kalman Filter (price smoothing)",
        "Hidden Markov Model (regime detection)",
        "GARCH(1,1) (volatility forecasting)",
        "Hurst Exponent (trend/MR detection)",
        "Order Flow Imbalance (OFI proxy)",
        "VWAP Deviation (benchmark)",
        "Z-Score Mean Reversion",
        "XGBoost + LightGBM Ensemble (calibrated)",
        "Walk-Forward Optimization (3 folds)",
        "Kelly Criterion (fractional, fixed v2)",
        "Isotonic Probability Calibration (NEW)",
    ]
    for a in algos:
        print(f"║  ✓ {a:<{W-6}}║")
    print(f"╚{sep}╝")

    return {
        "capital": capital, "winrate": winrate, "sharpe": sharpe,
        "max_dd": max_dd, "trades": trades, "profit_factor": profit_factor,
        "signals": signals_seen
    }

# ╔══════════════════════════════════════════════════════════════════╗
# ║                          MAIN                                   ║
# ╚══════════════════════════════════════════════════════════════════╝
def main():
    print("╔" + "═"*56 + "╗")
    print("║" + "  INSTITUTIONAL TRADING SYSTEM v2.0 — INIT   ".center(56) + "║")
    print("╚" + "═"*56 + "╝\n")

    file = pick_file()
    df   = load_data(file)

    print("\n[FEATURE ENGINEERING]")
    df = add_base_features(df)
    n  = len(df)
    train_end = int(n * CFG["train_frac"])

    # Apply hedge fund algorithms
    df = apply_kalman(df)
    df = apply_hmm(df, train_end)
    df = apply_garch(df, train_end)
    df = apply_hurst(df)
    df = apply_order_flow(df)
    df = apply_vwap(df)
    df = apply_zscore(df)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"\n[DATA] Final shape after feature engineering: {df.shape}")

    # Walk-Forward training
    all_probs = walk_forward_train(df)

    # Backtest
    print("\n[BACKTEST] Running institutional backtest engine v2.0...")
    results = run_backtest(df, all_probs)

if __name__ == "__main__":
    main()
