# =============================================================================
# Stock Price Prediction Using Random Forest and Boosting
# Subject: Artificial Intelligence & Machine Learning (AIML)
# Dataset: Yahoo Finance (yfinance)
# SDG: SDG 8 – Decent Work and Economic Growth
# =============================================================================

# ─────────────────────────────────────────────────────────────────────────────
# STEP 0: Install Required Libraries (Run once in terminal)
# ─────────────────────────────────────────────────────────────────────────────
# pip install yfinance pandas numpy matplotlib scikit-learn

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Import Libraries
# ─────────────────────────────────────────────────────────────────────────────
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Download Stock Data from Yahoo Finance
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("  Stock Price Prediction: Random Forest vs Gradient Boosting")
print("=" * 65)

TICKER = "AAPL"          # Stock ticker symbol (Apple Inc.)
START_DATE = "2018-01-01"
END_DATE   = "2024-01-01"

print(f"\n[INFO] Downloading {TICKER} stock data ({START_DATE} to {END_DATE})...")
df = yf.download(TICKER, start=START_DATE, end=END_DATE, auto_adjust=True)

# Flatten MultiIndex columns if present (yfinance v0.2+)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

print(f"[INFO] Downloaded {len(df)} rows.")
print("\n--- First 5 Rows of Raw Data ---")
print(df.head())
print("\n--- Dataset Info ---")
print(df.info())

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Data Preprocessing & Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────
print("\n[INFO] Performing feature engineering...")

# --- Handle Missing Values ---
df.dropna(inplace=True)  # Drop any rows with NaN

# --- Feature Engineering ---
# Moving Averages
df["MA_7"]  = df["Close"].rolling(window=7).mean()   # 7-day moving average
df["MA_21"] = df["Close"].rolling(window=21).mean()  # 21-day moving average
df["MA_50"] = df["Close"].rolling(window=50).mean()  # 50-day moving average

# Exponential Moving Average
df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()

# MACD (Moving Average Convergence Divergence)
df["MACD"] = df["EMA_12"] - df["EMA_26"]

# Daily Returns
df["Daily_Return"] = df["Close"].pct_change()

# Lag Features (Previous day's Close)
df["Lag_1"] = df["Close"].shift(1)   # Yesterday's price
df["Lag_2"] = df["Close"].shift(2)   # 2 days ago
df["Lag_5"] = df["Close"].shift(5)   # 5 days ago

# Volatility (7-day rolling std of returns)
df["Volatility_7"] = df["Daily_Return"].rolling(window=7).std()

# Price Range (High - Low)
df["Price_Range"] = df["High"] - df["Low"]

# Volume Change
df["Volume_Change"] = df["Volume"].pct_change()

# Drop NaN rows created by rolling/shift operations
df.dropna(inplace=True)

print(f"[INFO] Dataset after feature engineering: {df.shape[0]} rows, {df.shape[1]} columns")
print("\n--- Features Created ---")
print(df.columns.tolist())

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Define Features and Target Variable
# ─────────────────────────────────────────────────────────────────────────────

FEATURES = [
    "Open", "High", "Low", "Volume",
    "MA_7", "MA_21", "MA_50",
    "EMA_12", "EMA_26", "MACD",
    "Daily_Return", "Lag_1", "Lag_2", "Lag_5",
    "Volatility_7", "Price_Range", "Volume_Change"
]

TARGET = "Close"  # We predict the Closing price

X = df[FEATURES]
y = df[TARGET]

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Train-Test Split (80% train, 20% test) — Chronological Order
# ─────────────────────────────────────────────────────────────────────────────
split_ratio = 0.80
split_index = int(len(X) * split_ratio)

X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

print(f"\n[INFO] Train samples: {len(X_train)} | Test samples: {len(X_test)}")

# Optional: Feature Scaling (for Gradient Boosting — not strictly required but consistent)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6A: Random Forest Regressor
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("  MODEL A: Random Forest Regressor")
print("─" * 65)
print("""
Algorithm Explanation:
  Random Forest is an ensemble learning method that builds multiple
  decision trees during training and outputs the mean prediction of
  all individual trees. It reduces overfitting by using:
  - Bootstrap aggregation (Bagging)
  - Random feature selection at each split
  - Averaging predictions across all trees
""")

rf_model = RandomForestRegressor(
    n_estimators=200,       # Number of decision trees
    max_depth=10,           # Maximum depth of each tree
    min_samples_split=5,    # Minimum samples to split a node
    min_samples_leaf=2,     # Minimum samples at a leaf node
    max_features="sqrt",    # Number of features to consider at each split
    random_state=42,        # Reproducibility
    n_jobs=-1               # Use all CPU cores
)

print("[INFO] Training Random Forest...")
rf_model.fit(X_train_scaled, y_train)

rf_predictions = rf_model.predict(X_test_scaled)

# Evaluation Metrics
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))
rf_mae  = mean_absolute_error(y_test, rf_predictions)
rf_r2   = r2_score(y_test, rf_predictions)

print("\n--- Random Forest Results ---")
print(f"  RMSE  (Root Mean Squared Error) : {rf_rmse:.4f}")
print(f"  MAE   (Mean Absolute Error)     : {rf_mae:.4f}")
print(f"  R²    (R-Squared Score)         : {rf_r2:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6B: Gradient Boosting Regressor
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("  MODEL B: Gradient Boosting Regressor")
print("─" * 65)
print("""
Algorithm Explanation:
  Gradient Boosting is a sequential ensemble technique where each new
  tree is trained to correct the errors (residuals) made by the previous
  trees. It uses:
  - Sequential tree building (not parallel like Random Forest)
  - Gradient descent to minimize a loss function
  - Shrinkage (learning rate) to prevent overfitting
""")

gb_model = GradientBoostingRegressor(
    n_estimators=200,       # Number of boosting stages
    learning_rate=0.05,     # Shrinkage applied to each tree's contribution
    max_depth=5,            # Depth of each individual tree
    min_samples_split=5,
    min_samples_leaf=2,
    subsample=0.8,          # Fraction of samples for each tree (Stochastic GB)
    max_features="sqrt",
    random_state=42
)

print("[INFO] Training Gradient Boosting...")
gb_model.fit(X_train_scaled, y_train)

gb_predictions = gb_model.predict(X_test_scaled)

# Evaluation Metrics
gb_rmse = np.sqrt(mean_squared_error(y_test, gb_predictions))
gb_mae  = mean_absolute_error(y_test, gb_predictions)
gb_r2   = r2_score(y_test, gb_predictions)

print("\n--- Gradient Boosting Results ---")
print(f"  RMSE  (Root Mean Squared Error) : {gb_rmse:.4f}")
print(f"  MAE   (Mean Absolute Error)     : {gb_mae:.4f}")
print(f"  R²    (R-Squared Score)         : {gb_r2:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: Model Comparison Summary
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  MODEL COMPARISON SUMMARY")
print("=" * 65)
print(f"{'Metric':<30} {'Random Forest':>15} {'Grad. Boosting':>15}")
print("-" * 65)
print(f"{'RMSE (lower is better)':<30} {rf_rmse:>15.4f} {gb_rmse:>15.4f}")
print(f"{'MAE  (lower is better)':<30} {rf_mae:>15.4f} {gb_mae:>15.4f}")
print(f"{'R²   (higher is better)':<30} {rf_r2:>15.4f} {gb_r2:>15.4f}")
print("-" * 65)

best_model = "Gradient Boosting" if gb_r2 > rf_r2 else "Random Forest"
print(f"\n[RESULT] Best Model: {best_model}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 8: Visualization
# ─────────────────────────────────────────────────────────────────────────────
print("\n[INFO] Generating visualizations...")

test_dates = df.index[split_index:]

fig, axes = plt.subplots(3, 1, figsize=(15, 16))
fig.suptitle(f"Stock Price Prediction: {TICKER} | Random Forest vs Gradient Boosting",
             fontsize=15, fontweight="bold", y=0.98)

# ── Plot 1: Random Forest — Actual vs Predicted ──────────────────────────────
axes[0].plot(test_dates, y_test.values, label="Actual Price",
             color="#1f77b4", linewidth=1.8, alpha=0.9)
axes[0].plot(test_dates, rf_predictions, label="RF Predicted",
             color="#ff7f0e", linewidth=1.5, linestyle="--", alpha=0.85)
axes[0].fill_between(test_dates, y_test.values, rf_predictions,
                     alpha=0.08, color="orange")
axes[0].set_title(f"Random Forest — Actual vs Predicted  |  RMSE: {rf_rmse:.2f}  |  R²: {rf_r2:.4f}",
                  fontsize=11)
axes[0].set_ylabel("Price (USD)")
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)
axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

# ── Plot 2: Gradient Boosting — Actual vs Predicted ──────────────────────────
axes[1].plot(test_dates, y_test.values, label="Actual Price",
             color="#1f77b4", linewidth=1.8, alpha=0.9)
axes[1].plot(test_dates, gb_predictions, label="GB Predicted",
             color="#2ca02c", linewidth=1.5, linestyle="--", alpha=0.85)
axes[1].fill_between(test_dates, y_test.values, gb_predictions,
                     alpha=0.08, color="green")
axes[1].set_title(f"Gradient Boosting — Actual vs Predicted  |  RMSE: {gb_rmse:.2f}  |  R²: {gb_r2:.4f}",
                  fontsize=11)
axes[1].set_ylabel("Price (USD)")
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

# ── Plot 3: Metrics Comparison Bar Chart ─────────────────────────────────────
metrics = ["RMSE", "MAE", "R² Score"]
rf_vals = [rf_rmse, rf_mae, rf_r2]
gb_vals = [gb_rmse, gb_mae, gb_r2]

x = np.arange(len(metrics))
width = 0.35

bars1 = axes[2].bar(x - width/2, rf_vals, width, label="Random Forest",
                    color="#ff7f0e", alpha=0.85, edgecolor="black", linewidth=0.5)
bars2 = axes[2].bar(x + width/2, gb_vals, width, label="Gradient Boosting",
                    color="#2ca02c", alpha=0.85, edgecolor="black", linewidth=0.5)

axes[2].set_xticks(x)
axes[2].set_xticklabels(metrics, fontsize=11)
axes[2].set_title("Model Evaluation Metrics Comparison", fontsize=11)
axes[2].legend(fontsize=10)
axes[2].grid(True, axis="y", alpha=0.3)

# Value labels on bars
for bar in bars1:
    axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                 f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
for bar in bars2:
    axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                 f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("stock_prediction_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("[INFO] Chart saved as 'stock_prediction_results.png'")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 9: Feature Importance (Random Forest)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[INFO] Plotting feature importances...")

importances = rf_model.feature_importances_
feat_series = pd.Series(importances, index=FEATURES).sort_values(ascending=True)

fig2, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(feat_series)))
feat_series.plot(kind="barh", ax=ax, color=colors, edgecolor="black", linewidth=0.4)
ax.set_title(f"Random Forest — Feature Importance ({TICKER})", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
print("[INFO] Feature importance chart saved as 'feature_importance.png'")

# ─────────────────────────────────────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  PROJECT EXECUTION COMPLETE")
print("=" * 65)
print(f"""
Summary:
  Ticker         : {TICKER}
  Date Range     : {START_DATE} to {END_DATE}
  Train samples  : {len(X_train)}
  Test samples   : {len(X_test)}
  Features used  : {len(FEATURES)}

  Random Forest   → RMSE: {rf_rmse:.2f} | MAE: {rf_mae:.2f} | R²: {rf_r2:.4f}
  Grad. Boosting  → RMSE: {gb_rmse:.2f} | MAE: {gb_mae:.2f} | R²: {gb_r2:.4f}

  Best Performing Model: {best_model}
""")
