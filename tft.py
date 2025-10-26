"""
Stock Price Prediction using Temporal Fusion Transformer (TFT)
OPTIMIZED VERSION with Hyperparameter Tuning and Extended Training
For professional stock market analysis
"""

# ============================================================================
# INSTALL REQUIRED LIBRARIES (run in terminal/command prompt)
# ============================================================================
# pip install yfinance pytorch-forecasting pytorch-lightning pandas numpy matplotlib ta optuna optuna-integration[pytorch_lightning]

# ============================================================================
# IMPORTS
# ============================================================================
import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

import torch
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import RMSE
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
import optuna

# Technical indicators library
import ta

# ============================================================================
# CONFIGURATION CONSTANTS
# ============================================================================
RETURN_LAGS: List[int] = [1, 2, 3, 5, 10, 20]
ROLLING_WINDOWS: List[int] = [5, 10, 20]
PRICE_DISTANCE_WINDOWS: List[int] = [5, 20]
DEFAULT_ENCODER_LENGTH: int = 60
DEFAULT_PREDICTION_LENGTH: int = 7
DEFAULT_VALIDATION_SIZE: float = 0.15
SEED_VALUE: int = 42

# ============================================================================
# STEP 1: GET STOCK DATA
# ============================================================================
def fetch_stock_data(ticker="HDFCBANK.NS", start_date="2020-01-01", end_date=None):
    """
    Fetch historical stock data from Yahoo Finance
    """
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    
    print(f"Fetching data for {ticker} from {start_date} to {end_date}...")
    data = yf.download(ticker, start=start_date, end=end_date, progress=False)
    
    # Flatten multi-level columns if they exist
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
    
    # Reset index to make Date a column
    data.reset_index(inplace=True)
    
    # Ensure proper column names
    data.columns = data.columns.str.strip()
    
    print(f"✓ Data fetched: {len(data)} rows")
    return data

# ============================================================================
# STEP 2: CALCULATE TECHNICAL INDICATORS
# ============================================================================
def add_technical_indicators(df):
    """
    Add comprehensive technical indicators to the dataframe
    """
    print("Calculating technical indicators...")
    
    data = df.copy()
    
    # Ensure proper data types
    for col in ['Close', 'Open', 'High', 'Low', 'Volume']:
        if isinstance(data[col], pd.DataFrame):
            data[col] = data[col].squeeze()
        data[col] = pd.to_numeric(data[col], errors='coerce')
    
    # Momentum Indicators
    data['RSI'] = ta.momentum.RSIIndicator(close=data['Close'], window=14).rsi()
    data['RSI_Fast'] = ta.momentum.RSIIndicator(close=data['Close'], window=7).rsi()
    data['Stochastic'] = ta.momentum.StochasticOscillator(
        high=data['High'], low=data['Low'], close=data['Close']
    ).stoch()
    
    # MACD
    macd = ta.trend.MACD(close=data['Close'])
    data['MACD'] = macd.macd()
    data['MACD_Signal'] = macd.macd_signal()
    data['MACD_Diff'] = macd.macd_diff()
    
    # Moving Averages
    data['SMA_10'] = ta.trend.SMAIndicator(close=data['Close'], window=10).sma_indicator()
    data['SMA_20'] = ta.trend.SMAIndicator(close=data['Close'], window=20).sma_indicator()
    data['SMA_50'] = ta.trend.SMAIndicator(close=data['Close'], window=50).sma_indicator()
    data['SMA_200'] = ta.trend.SMAIndicator(close=data['Close'], window=200).sma_indicator()
    
    data['EMA_10'] = ta.trend.EMAIndicator(close=data['Close'], window=10).ema_indicator()
    data['EMA_20'] = ta.trend.EMAIndicator(close=data['Close'], window=20).ema_indicator()
    data['EMA_50'] = ta.trend.EMAIndicator(close=data['Close'], window=50).ema_indicator()
    
    # Bollinger Bands
    bollinger = ta.volatility.BollingerBands(close=data['Close'], window=20, window_dev=2)
    data['BB_High'] = bollinger.bollinger_hband()
    data['BB_Low'] = bollinger.bollinger_lband()
    data['BB_Mid'] = bollinger.bollinger_mavg()
    data['BB_Width'] = bollinger.bollinger_wband()
    
    # Volatility Indicators
    data['ATR'] = ta.volatility.AverageTrueRange(
        high=data['High'], low=data['Low'], close=data['Close']
    ).average_true_range()
    
    # Volume Indicators
    data['Volume_SMA'] = ta.trend.SMAIndicator(close=data['Volume'], window=20).sma_indicator()
    data['Volume_Ratio'] = data['Volume'] / data['Volume_SMA']
    data['OBV'] = ta.volume.OnBalanceVolumeIndicator(
        close=data['Close'], volume=data['Volume']
    ).on_balance_volume()
    
    # Price-based features
    data['Price_Change'] = data['Close'].pct_change() * 100
    data['High_Low_Pct'] = ((data['High'] - data['Low']) / data['Close']) * 100
    data['Close_Open_Pct'] = ((data['Close'] - data['Open']) / data['Open']) * 100
    
    # Trend indicators
    data['ADX'] = ta.trend.ADXIndicator(
        high=data['High'], low=data['Low'], close=data['Close']
    ).adx()
    
    # Day of week and month (cyclical features)
    data['Day_of_Week'] = pd.to_datetime(data['Date']).dt.dayofweek
    data['Month'] = pd.to_datetime(data['Date']).dt.month
    
    print(f"✓ Technical indicators added. Shape: {data.shape}")
    return data

# ============================================================================
# STEP 3: PREPROCESS DATA
# ============================================================================
def preprocess_data(data):
    """
    Clean and prepare data for modeling with return-based features.
    """
    print("Preprocessing data...")

    data = data.sort_values("Date").reset_index(drop=True).copy()

    # Log return target and autoregressive features
    safe_close = data["Close"].clip(lower=1e-9)
    data["Log_Close"] = np.log(safe_close)
    data["Log_Return"] = data["Log_Close"].diff()

    for lag in RETURN_LAGS:
        data[f"Log_Return_Lag_{lag}"] = data["Log_Return"].shift(lag)

    for window in ROLLING_WINDOWS:
        rolling = data["Log_Return"].rolling(window=window)
        data[f"Return_Rolling_Mean_{window}"] = rolling.mean()
        data[f"Return_Rolling_Std_{window}"] = rolling.std(ddof=0)

    for window in PRICE_DISTANCE_WINDOWS:
        rolling_min = data["Close"].rolling(window=window).min()
        rolling_max = data["Close"].rolling(window=window).max()
        data[f"Close_Distance_Min_{window}"] = np.where(
            data["Close"] != 0,
            (data["Close"] - rolling_min) / data["Close"] * 100,
            0.0,
        )
        data[f"Close_Distance_Max_{window}"] = np.where(
            data["Close"] != 0,
            (rolling_max - data["Close"]) / data["Close"] * 100,
            0.0,
        )

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna().reset_index(drop=True)
    data = data.drop(columns=["Log_Close"], errors="ignore")

    data["time_idx"] = range(len(data))
    data["group"] = "STOCK"

    print(f"✓ Data preprocessed. Final shape: {data.shape}")
    print(f"  Date range: {data['Date'].min()} to {data['Date'].max()}")

    return data

# ============================================================================
# STEP 4: CREATE TIMESERIES DATASET
# ============================================================================
def create_dataset(
    data,
    max_encoder_length: int = DEFAULT_ENCODER_LENGTH,
    max_prediction_length: int = DEFAULT_PREDICTION_LENGTH,
    validation_size: float = DEFAULT_VALIDATION_SIZE,
    batch_size: int = 64,
    val_batch_size: Optional[int] = None,
):
    """
    Create TimeSeriesDataSet objects and corresponding dataloaders.
    """
    print("\nCreating TimeSeriesDataSet...")
    print(f"  - Encoder length: {max_encoder_length} days")
    print(f"  - Prediction length: {max_prediction_length} days")
    print(f"  - Validation split: {validation_size*100:.0f}%")

    max_time_idx = int(data["time_idx"].max())
    training_cutoff = int(max_time_idx * (1 - validation_size))

    base_unknown_reals: List[str] = [
        "Close", "Open", "High", "Low", "Volume",
        "RSI", "RSI_Fast", "Stochastic",
        "MACD", "MACD_Signal", "MACD_Diff",
        "EMA_10", "EMA_20", "EMA_50",
        "SMA_20", "SMA_50", "SMA_200",
        "BB_High", "BB_Low", "BB_Width",
        "ATR", "Volume_SMA", "Volume_Ratio", "OBV",
        "High_Low_Pct", "Close_Open_Pct", "ADX",
        "Log_Return",
    ]

    lag_features = [f"Log_Return_Lag_{lag}" for lag in RETURN_LAGS]
    rolling_mean_features = [f"Return_Rolling_Mean_{window}" for window in ROLLING_WINDOWS]
    rolling_std_features = [f"Return_Rolling_Std_{window}" for window in ROLLING_WINDOWS]
    price_distance_features = [
        f"Close_Distance_Min_{window}" for window in PRICE_DISTANCE_WINDOWS
    ] + [
        f"Close_Distance_Max_{window}" for window in PRICE_DISTANCE_WINDOWS
    ]

    time_varying_unknown = list(
        dict.fromkeys(
            base_unknown_reals + lag_features + rolling_mean_features + rolling_std_features + price_distance_features
        )
    )
    time_varying_known = ["time_idx", "Day_of_Week", "Month"]

    training = TimeSeriesDataSet(
        data[lambda x: x.time_idx <= training_cutoff],
        time_idx="time_idx",
        target="Log_Return",
        group_ids=["group"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["group"],
        time_varying_known_reals=time_varying_known,
        time_varying_unknown_reals=time_varying_unknown,
        target_normalizer=GroupNormalizer(groups=["group"]),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training, data, predict=True, stop_randomization=True
    )

    val_batch_size = val_batch_size or max(batch_size, 64)
    train_dataloader = training.to_dataloader(
        train=True, batch_size=batch_size, num_workers=0, shuffle=True
    )
    val_dataloader = validation.to_dataloader(
        train=False, batch_size=val_batch_size, num_workers=0, shuffle=False
    )

    print("✓ Dataset created:")
    print(
        f"  - Training period: {data[data.time_idx <= training_cutoff]['Date'].min()} to "
        f"{data[data.time_idx <= training_cutoff]['Date'].max()}"
    )
    if training_cutoff + 1 < len(data):
        print(
            f"  - Validation period: {data[data.time_idx > training_cutoff]['Date'].min()} to "
            f"{data[data.time_idx > training_cutoff]['Date'].max()}"
        )
    print(f"  - Training samples: {len(training)}")

    return training, validation, train_dataloader, val_dataloader

# ============================================================================
# STEP 5: HYPERPARAMETER OPTIMIZATION WITH OPTUNA
# ============================================================================
def objective(trial, training: TimeSeriesDataSet, validation: TimeSeriesDataSet):
    """
    Objective function for Optuna hyperparameter optimization.
    """
    seed_everything(SEED_VALUE, workers=True)

    hidden_size = trial.suggest_int("hidden_size", 32, 160, step=16)
    attention_head_size = trial.suggest_int("attention_head_size", 1, 8)
    dropout = trial.suggest_float("dropout", 0.05, 0.3)
    hidden_continuous_size = trial.suggest_int("hidden_continuous_size", 8, 64, step=8)
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 3e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 48, 64, 96, 128])

    train_loader = training.to_dataloader(
        train=True, batch_size=batch_size, num_workers=0, shuffle=True
    )
    val_loader = validation.to_dataloader(
        train=False, batch_size=max(batch_size, 64), num_workers=0, shuffle=False
    )

    try:
        model = TemporalFusionTransformer.from_dataset(
            training,
            learning_rate=learning_rate,
            hidden_size=hidden_size,
            attention_head_size=attention_head_size,
            dropout=dropout,
            hidden_continuous_size=hidden_continuous_size,
            optimizer="adamw",
            weight_decay=weight_decay,
            loss=RMSE(),
            reduce_on_plateau_patience=3,
        )
    except Exception as exc:
        print(f"Trial setup failed: {exc}")
        return float("inf")

    trainer = Trainer(
        max_epochs=15,
        accelerator="auto",
        gradient_clip_val=0.1,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        enable_checkpointing=False,
    )

    try:
        try:
            trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
        except TypeError:
            trainer.fit(model, train_loader, val_loader)
    except Exception as exc:
        print(f"Trial failed during training: {exc}")
        return float("inf")

    val_loss = trainer.callback_metrics.get("val_loss") or trainer.logged_metrics.get("val_loss")
    if val_loss is not None:
        try:
            return float(val_loss.cpu().item())
        except Exception:
            return float(val_loss)

    model.eval()
    losses = []
    with torch.no_grad():
        for batch in val_loader:
            x, y = batch
            prediction = model(x)
            target = y[0]
            loss = model.loss(prediction, target)
            if torch.isfinite(loss):
                losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("inf")


def optimize_hyperparameters(training, validation, n_trials: int = 20):
    """
    Run Optuna optimization to find best hyperparameters.
    """
    print("\n" + "=" * 70)
    print("HYPERPARAMETER OPTIMIZATION WITH OPTUNA")
    print("=" * 70)
    print(f"Running {n_trials} trials to find optimal hyperparameters...")
    print("This may take 10-20 minutes depending on your hardware.\n")

    study = optuna.create_study(
        direction="minimize",
        study_name="tft_optimization",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=3),
    )

    study.optimize(
        lambda trial: objective(trial, training, validation),
        n_trials=n_trials,
        show_progress_bar=True,
        catch=(Exception,),
    )

    valid_trials = [t for t in study.trials if t.value is not None and t.value != float("inf")]

    print("\n" + "=" * 70)
    print("OPTIMIZATION COMPLETE!")
    print("=" * 70)

    if valid_trials:
        best_trial = min(valid_trials, key=lambda t: t.value)
        print(f"\nBest trial value (val_loss): {best_trial.value:.4f}")
        print("\nBest hyperparameters:")
        for key, value in best_trial.params.items():
            print(f"  {key}: {value}")

        print("\nTop 5 Trials:")
        print(f"{'Trial':<8} {'Value':<12} {'Params'}")
        print("-" * 70)
        for trial in sorted(valid_trials, key=lambda t: t.value)[:5]:
            params_str = (
                f"hs={trial.params.get('hidden_size', 'N/A')}, "
                f"ah={trial.params.get('attention_head_size', 'N/A')}, "
                f"lr={trial.params.get('learning_rate', 0):.4f}, "
                f"wd={trial.params.get('weight_decay', 0):.2e}"
            )
            print(f"{trial.number:<8} {trial.value:<12.4f} {params_str}")

        print("=" * 70 + "\n")
        return best_trial.params

    print("\n⚠ All trials failed. Using default parameters.")
    print("=" * 70 + "\n")
    return {
        "hidden_size": 64,
        "attention_head_size": 4,
        "dropout": 0.1,
        "hidden_continuous_size": 32,
        "learning_rate": 0.003,
        "weight_decay": 1e-4,
        "batch_size": 64,
    }

# ============================================================================
# STEP 6: TRAIN FINAL MODEL WITH BEST HYPERPARAMETERS
# ============================================================================
def train_optimized_model(
    training: TimeSeriesDataSet,
    validation: TimeSeriesDataSet,
    best_params: Dict[str, float],
    max_epochs: int = 150,
):
    """
    Train the final model with optimized hyperparameters and extended training.
    """
    seed_everything(SEED_VALUE, workers=True)

    print("\n" + "=" * 70)
    print("TRAINING OPTIMIZED TFT MODEL WITH EXTENDED EPOCHS")
    print("=" * 70)

    os.makedirs("checkpoints", exist_ok=True)

    early_stop = EarlyStopping(
        monitor="val_loss",
        min_delta=1e-4,
        patience=20,
        verbose=False,
        mode="min",
    )

    checkpoint = ModelCheckpoint(
        dirpath="checkpoints",
        filename="best_tft_model-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    logger = TensorBoardLogger("lightning_logs", name="tft_stock_prediction")

    trainer = Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        gradient_clip_val=0.1,
        callbacks=[early_stop, checkpoint, lr_monitor],
        logger=logger,
        enable_progress_bar=True,
        enable_model_summary=False,
    )

    batch_size = int(best_params.get("batch_size", 64))
    val_batch_size = max(batch_size, 64)
    train_dataloader = training.to_dataloader(
        train=True, batch_size=batch_size, num_workers=0, shuffle=True
    )
    val_dataloader = validation.to_dataloader(
        train=False, batch_size=val_batch_size, num_workers=0, shuffle=False
    )

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=best_params.get("learning_rate", 0.003),
        hidden_size=best_params.get("hidden_size", 64),
        attention_head_size=best_params.get("attention_head_size", 4),
        dropout=best_params.get("dropout", 0.1),
        hidden_continuous_size=best_params.get("hidden_continuous_size", 32),
        optimizer="adamw",
        weight_decay=best_params.get("weight_decay", 1e-4),
        loss=RMSE(),
        reduce_on_plateau_patience=5,
    )

    print("\nModel Configuration:")
    print(f"  Parameters: {tft.size()/1e3:.1f}k")
    print(f"  Hidden size: {best_params.get('hidden_size', 64)}")
    print(f"  Attention heads: {best_params.get('attention_head_size', 4)}")
    print(f"  Hidden continuous size: {best_params.get('hidden_continuous_size', 32)}")
    print(f"  Dropout: {best_params.get('dropout', 0.1):.3f}")
    print(f"  Learning rate: {best_params.get('learning_rate', 0.003):.6f}")
    print(f"  Weight decay: {best_params.get('weight_decay', 1e-4):.2e}")
    print(f"  Batch size: {batch_size}")
    print(f"  Max epochs: {max_epochs}")
    print("\nTraining in progress...\n")

    try:
        try:
            trainer.fit(tft, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)
        except TypeError:
            trainer.fit(tft, train_dataloader, val_dataloader)
    except Exception as exc:
        print(f"Training encountered an issue: {exc}")

    best_val = trainer.callback_metrics.get("val_loss")
    if best_val is not None:
        try:
            best_val = float(best_val.cpu().item())
        except Exception:
            best_val = float(best_val)
        print(f"\nBest validation loss observed: {best_val:.6f}")

    if hasattr(checkpoint, "best_model_path") and checkpoint.best_model_path:
        try:
            print(f"\n✓ Loading best model from: {checkpoint.best_model_path}")
            tft = TemporalFusionTransformer.load_from_checkpoint(checkpoint.best_model_path)
        except Exception as exc:
            print(f"✓ Using final model state (checkpoint reload failed: {exc})")

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED!")
    print("=" * 70 + "\n")

    return tft, trainer, train_dataloader, val_dataloader

# ============================================================================
# STEP 7: COMPREHENSIVE MODEL EVALUATION
# ============================================================================
def evaluate_model(model, val_dataloader, data: pd.DataFrame):
    """
    Comprehensive model evaluation using return- and price-based metrics.
    """
    print("\n" + "=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)

    model.eval()
    predicted_returns: List[torch.Tensor] = []
    actual_returns: List[torch.Tensor] = []
    time_indices: List[torch.Tensor] = []

    with torch.no_grad():
        for batch in val_dataloader:
            x, y = batch
            batch_pred = model(x)
            batch_target = y[0]
            decoder_lengths = x["decoder_lengths"]
            decoder_time_idx = x["decoder_time_idx"]

            for idx in range(batch_pred.size(0)):
                length = int(decoder_lengths[idx].item())
                if length <= 0:
                    continue
                predicted_returns.append(batch_pred[idx, :length].detach().cpu())
                actual_returns.append(batch_target[idx, :length].detach().cpu())
                time_indices.append(decoder_time_idx[idx, :length].detach().cpu())

    if not predicted_returns:
        print("⚠ No validation predictions available for evaluation.")
        return pd.DataFrame(), {}

    pred_returns = torch.cat(predicted_returns).numpy()
    true_returns = torch.cat(actual_returns).numpy()
    idx_arr = torch.cat(time_indices).numpy().astype(int)

    finite_mask = np.isfinite(pred_returns) & np.isfinite(true_returns)
    pred_returns = pred_returns[finite_mask]
    true_returns = true_returns[finite_mask]
    idx_arr = idx_arr[finite_mask]

    epsilon = 1e-8
    mae = float(np.mean(np.abs(true_returns - pred_returns)))
    rmse = float(np.sqrt(np.mean((true_returns - pred_returns) ** 2)))
    denom = np.sum((true_returns - np.mean(true_returns)) ** 2)
    r2 = float(1 - (np.sum((true_returns - pred_returns) ** 2) / (denom + epsilon)))
    mape = float(
        np.mean(
            np.abs(true_returns - pred_returns)
            / np.clip(np.abs(true_returns), epsilon, None)
        )
        * 100
    )

    close_series = data.set_index("time_idx")["Close"]
    prev_close = close_series.reindex(idx_arr - 1).to_numpy()
    actual_close = close_series.reindex(idx_arr).to_numpy()
    price_pred = prev_close * np.exp(pred_returns)

    price_mask = (
        np.isfinite(prev_close)
        & np.isfinite(actual_close)
        & np.isfinite(price_pred)
    )
    prev_close = prev_close[price_mask]
    actual_close = actual_close[price_mask]
    price_pred = price_pred[price_mask]
    price_time_idx = idx_arr[price_mask]
    price_returns = pred_returns[price_mask]
    price_true_returns = true_returns[price_mask]

    price_mae = float(np.mean(np.abs(actual_close - price_pred))) if len(price_pred) else float("nan")
    price_rmse = float(np.sqrt(np.mean((actual_close - price_pred) ** 2))) if len(price_pred) else float("nan")
    directional_accuracy = float(
        np.mean(
            np.sign(actual_close - prev_close) == np.sign(price_pred - prev_close)
        )
        * 100
    ) if len(price_pred) else float("nan")

    print("\nReturn-level metrics:")
    print(f"  Return MAE:  {mae:.6f}")
    print(f"  Return RMSE: {rmse:.6f}")
    print(f"  Return MAPE: {mape:.2f}%")
    print(f"  Return R²:   {r2:.4f}")

    print("\nPrice-level metrics:")
    if len(price_pred):
        print(f"  Price MAE:   ₹{price_mae:.2f}")
        print(f"  Price RMSE:  ₹{price_rmse:.2f}")
        print(f"  Directional Accuracy: {directional_accuracy:.2f}%")
    else:
        print("  ⚠ Insufficient data to compute price-level metrics.")

    print("=" * 70 + "\n")

    evaluation_df = pd.DataFrame(
        {
            "time_idx": price_time_idx,
            "Actual_Return": price_true_returns,
            "Predicted_Return": price_returns,
            "Previous_Close": prev_close,
            "Actual_Close": actual_close,
            "Predicted_Close": price_pred,
        }
    ).sort_values("time_idx").reset_index(drop=True)

    metrics = {
        "Return_MAE": mae,
        "Return_RMSE": rmse,
        "Return_MAPE": mape,
        "Return_R2": r2,
        "Price_MAE": price_mae,
        "Price_RMSE": price_rmse,
        "Directional_Accuracy": directional_accuracy,
    }

    return evaluation_df, metrics

# ============================================================================
# STEP 8: VISUALIZE PREDICTIONS
# ============================================================================
def plot_predictions(model, validation: TimeSeriesDataSet, data: pd.DataFrame, n_samples: int = 1):
    """
    Visualize model predictions at both return and price levels.
    """
    print("Creating prediction visualizations...")

    dataloader = validation.to_dataloader(train=False, batch_size=1, num_workers=0)
    indexed_data = data.set_index("time_idx")

    plotted = 0
    with torch.no_grad():
        for batch in dataloader:
            if plotted >= n_samples:
                break

            x, y = batch
            length = int(x["decoder_lengths"][0].item())
            if length <= 0:
                continue

            time_idx = x["decoder_time_idx"][0, :length].detach().cpu().numpy().astype(int)
            base_idx = time_idx[0] - 1
            if base_idx not in indexed_data.index:
                continue

            predicted_returns = model(x)[0, :length].detach().cpu().numpy()
            actual_returns = y[0][0, :length].detach().cpu().numpy()

            prev_price = float(indexed_data.loc[base_idx, "Close"])
            predicted_prices = []
            current_price = prev_price
            for ret in predicted_returns:
                current_price = current_price * np.exp(ret)
                predicted_prices.append(current_price)
            predicted_prices = np.array(predicted_prices)

            actual_prices = indexed_data.reindex(time_idx)["Close"].to_numpy()
            dates = indexed_data.reindex(time_idx)["Date"].to_numpy()

            fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

            axes[0].plot(dates, actual_returns, label="Actual Log Return", marker="o")
            axes[0].plot(dates, predicted_returns, label="Predicted Log Return", marker="o")
            axes[0].axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.5)
            axes[0].set_ylabel("Log Return", fontsize=12)
            axes[0].set_title(f"Return Diagnostics (Sample {plotted + 1})", fontsize=14, fontweight="bold")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(dates, actual_prices, label="Actual Close", marker="o")
            axes[1].plot(dates, predicted_prices, label="Predicted Close", marker="o")
            axes[1].set_ylabel("Price (₹)", fontsize=12)
            axes[1].set_xlabel("Date", fontsize=12)
            axes[1].set_title("Reconstructed Price Path", fontsize=14, fontweight="bold")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()

            plotted += 1

    if plotted == 0:
        print("⚠ No samples available for plotting.")

# ============================================================================
# STEP 9: FUTURE PREDICTIONS WITH CONFIDENCE INTERVALS
# ============================================================================
def predict_future(
    model,
    data: pd.DataFrame,
    training: TimeSeriesDataSet,
    days_ahead: int = DEFAULT_PREDICTION_LENGTH,
):
    """
    Predict future log returns and reconstruct price paths with confidence bands.
    """
    print(f"\n{'=' * 70}")
    print(f"FUTURE PRICE PREDICTIONS ({days_ahead} DAYS)")
    print(f"{'=' * 70}")

    seed_everything(SEED_VALUE, workers=True)

    def returns_to_prices(base_price: float, returns: np.ndarray) -> np.ndarray:
        prices = []
        current = base_price
        for ret in returns:
            current = current * np.exp(ret)
            prices.append(current)
        return np.array(prices)

    last_close = float(data["Close"].iloc[-1])
    last_date = data["Date"].iloc[-1]

    try:
        predict_dataset = TimeSeriesDataSet.from_dataset(
            training, data, predict=True, stop_randomization=True
        )
        dataloader = predict_dataset.to_dataloader(train=False, batch_size=1, num_workers=0)

        prediction_output = model.predict(dataloader, mode="prediction", return_x=True)
        raw_predictions = prediction_output.output[0].detach().cpu().numpy()
        decoder_len = int(prediction_output.x["decoder_lengths"][0].item())
        predicted_returns = raw_predictions[:decoder_len]

        quantile_output = None
        try:
            if hasattr(model.loss, "quantiles"):
                quantile_output = model.predict(dataloader, mode="quantiles", return_x=True)
        except Exception:
            quantile_output = None
    except Exception as exc:
        print(f"⚠ Falling back to volatility-based forecast due to: {exc}")
        predicted_returns = np.zeros(days_ahead)
        quantile_output = None

    if len(predicted_returns) == 0:
        predicted_returns = np.zeros(days_ahead)

    predicted_returns = predicted_returns[:days_ahead]
    recent_returns = data["Log_Return"].dropna()
    fallback_vol = recent_returns.tail(60).std() if not recent_returns.empty else 0.01

    if quantile_output and isinstance(quantile_output, dict):
        lower_returns = quantile_output[0.1][0].detach().cpu().numpy()[:days_ahead]
        upper_returns = quantile_output[0.9][0].detach().cpu().numpy()[:days_ahead]
    else:
        band_scale = 1.2816  # ~80% confidence interval
        lower_returns = predicted_returns - band_scale * fallback_vol
        upper_returns = predicted_returns + band_scale * fallback_vol

    def pad_series(arr: np.ndarray) -> np.ndarray:
        if len(arr) >= days_ahead:
            return arr[:days_ahead]
        if len(arr) == 0:
            return np.zeros(days_ahead)
        return np.pad(arr, (0, days_ahead - len(arr)), mode="edge")

    predicted_returns = pad_series(np.asarray(predicted_returns))
    lower_returns = pad_series(np.asarray(lower_returns))
    upper_returns = pad_series(np.asarray(upper_returns))

    predicted_prices = returns_to_prices(last_close, predicted_returns)
    lower_prices = returns_to_prices(last_close, lower_returns)
    upper_prices = returns_to_prices(last_close, upper_returns)

    price_bounds = np.vstack([lower_prices, upper_prices])
    lower_prices = np.min(price_bounds, axis=0)
    upper_prices = np.max(price_bounds, axis=0)

    future_dates = []
    current_date = pd.Timestamp(last_date)
    while len(future_dates) < days_ahead:
        current_date += timedelta(days=1)
        if current_date.weekday() < 5:
            future_dates.append(current_date)

    results = pd.DataFrame(
        {
            "Date": future_dates,
            "Predicted_Price": predicted_prices,
            "Lower_Bound_10%": lower_prices,
            "Upper_Bound_90%": upper_prices,
        }
    )
    results["Price_Range"] = results["Upper_Bound_90%"] - results["Lower_Bound_10%"]
    results.attrs["predicted_returns"] = predicted_returns
    results.attrs["last_close"] = last_close

    final_prediction = float(predicted_prices[-1]) if len(predicted_prices) else last_close
    change_pct = ((final_prediction - last_close) / last_close) * 100 if last_close else 0.0
    avg_daily_change = change_pct / days_ahead if days_ahead else 0.0

    print("\nCurrent Market Status:")
    print(f"  Last Known Price ({pd.Timestamp(last_date).date()}): ₹{last_close:.2f}")
    print(f"  Last Close Date: {pd.Timestamp(last_date).strftime('%A, %B %d, %Y')}")

    print("\nForecast Summary:")
    print(f"  Forecast Horizon: {days_ahead} trading days")
    print(f"  Final Predicted Price: ₹{final_prediction:.2f}")
    print(f"  Expected Change: {change_pct:+.2f}%")
    print(f"  Average Daily Change: {avg_daily_change:+.2f}%")

    print("\n  Market Outlook: ", end="")
    if change_pct > 5:
        print("🚀 STRONG BULLISH - Significant upside expected")
    elif change_pct > 2:
        print("📈 BULLISH - Moderate upside expected")
    elif change_pct > -2:
        print("➡️  NEUTRAL - Sideways movement expected")
    elif change_pct > -5:
        print("📉 BEARISH - Moderate downside expected")
    else:
        print("⚠️  STRONG BEARISH - Significant downside expected")

    print("\n" + "-" * 70)
    print("Detailed Daily Predictions:")
    print("-" * 70)
    for _, row in results.iterrows():
        daily_change = ((row["Predicted_Price"] - last_close) / last_close) * 100 if last_close else 0.0
        print(
            f"  {row['Date'].strftime('%Y-%m-%d')}: ₹{row['Predicted_Price']:.2f} "
            f"(Range: ₹{row['Lower_Bound_10%']:.2f} - ₹{row['Upper_Bound_90%']:.2f}) "
            f"[{daily_change:+.2f}%]"
        )

    print("=" * 70 + "\n")

    plt.figure(figsize=(14, 7))
    historical_window = data.tail(30)
    plt.plot(historical_window["Date"], historical_window["Close"], label="Historical Prices", color="blue", linewidth=2)
    plt.plot(results["Date"], results["Predicted_Price"], label="Predicted Prices", color="red", linewidth=2, marker="o")
    plt.fill_between(
        results["Date"],
        results["Lower_Bound_10%"],
        results["Upper_Bound_90%"],
        alpha=0.3,
        color="red",
        label="Forecast Band",
    )
    plt.axvline(x=last_date, color="green", linestyle="--", alpha=0.5, label="Prediction Start")
    plt.title(f"Stock Price Forecast - Next {days_ahead} Trading Days", fontsize=16, fontweight="bold")
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Price (₹)", fontsize=12)
    plt.legend(loc="best", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    return results

# ============================================================================
# STEP 10: SAVE AND LOAD MODEL
# ============================================================================
def save_model(model, filepath="models/best_tft_model.ckpt"):
    """Save trained model using PyTorch Lightning checkpoint"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    try:
        # Use PyTorch Lightning's save method instead of pickle
        model.save_checkpoint(filepath)
        print(f"✓ Model saved to {filepath}")
    except Exception as e:
        print(f"⚠ Could not save model: {e}")
        print("  Model is still available in memory for predictions")

def load_model(filepath="models/best_tft_model.ckpt"):
    """Load trained model from checkpoint"""
    try:
        model = TemporalFusionTransformer.load_from_checkpoint(filepath)
        print(f"✓ Model loaded from {filepath}")
        return model
    except Exception as e:
        print(f"⚠ Could not load model: {e}")
        return None

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main(
    ticker: str = "HDFCBANK.NS",
    start_date: str = "2020-01-01",
    optimize: bool = True,
    n_trials: int = 30,
    max_epochs: int = 150,
    max_encoder_length: int = DEFAULT_ENCODER_LENGTH,
    max_prediction_length: int = DEFAULT_PREDICTION_LENGTH,
    validation_size: float = DEFAULT_VALIDATION_SIZE,
):
    """
    Main execution workflow for training, evaluation, and forecasting.
    """
    seed_everything(SEED_VALUE, workers=True)

    print("\n" + "=" * 70)
    print("OPTIMIZED STOCK PRICE PREDICTION WITH TFT")
    print("Professional Stock Market Analysis System")
    print("=" * 70 + "\n")

    data = fetch_stock_data(ticker, start_date)
    data = add_technical_indicators(data)
    data = preprocess_data(data)

    training, validation, train_dataloader, val_dataloader = create_dataset(
        data,
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        validation_size=validation_size,
        batch_size=64,
    )

    if optimize:
        best_params = optimize_hyperparameters(training, validation, n_trials=n_trials)
    else:
        best_params = {
            "hidden_size": 64,
            "attention_head_size": 4,
            "dropout": 0.1,
            "hidden_continuous_size": 32,
            "learning_rate": 0.003,
            "weight_decay": 1e-4,
            "batch_size": 64,
        }
        print("Skipping optimization, using default parameters")

    best_params.setdefault("batch_size", 64)
    best_params.setdefault("weight_decay", 1e-4)

    model, trainer, train_dataloader, val_dataloader = train_optimized_model(
        training, validation, best_params, max_epochs
    )

    evaluation_df, metrics = evaluate_model(model, val_dataloader, data)

    plot_predictions(model, validation, data, n_samples=1)

    future_predictions = predict_future(
        model, data, training, days_ahead=max_prediction_length
    )

    try:
        save_model(model, f"models/{ticker}_optimized_model.ckpt")
    except Exception as exc:
        print(f"⚠ Model save skipped: {exc}")
        print("  Model is available in memory for this session")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\n✓ Model trained and optimized for {ticker}")
    print(f"✓ Return MAE:  {metrics.get('Return_MAE', float('nan')):.6f}")
    print(f"✓ Return RMSE: {metrics.get('Return_RMSE', float('nan')):.6f}")
    print(f"✓ Price MAE:   ₹{metrics.get('Price_MAE', float('nan')):.2f}")
    print(f"✓ Price RMSE:  ₹{metrics.get('Price_RMSE', float('nan')):.2f}")
    print(f"✓ Directional Accuracy: {metrics.get('Directional_Accuracy', float('nan')):.2f}%")
    print("=" * 70 + "\n")

    return model, data, training, metrics, future_predictions, best_params

# ============================================================================
# QUICK PREDICTION FUNCTION (For Production Use)
# ============================================================================
def quick_predict(ticker: str = "HDFCBANK.NS", days_ahead: int = DEFAULT_PREDICTION_LENGTH, use_saved_model: bool = False):
    """
    Quick prediction entry point that loads a saved model if available or trains a lightweight model.
    """
    seed_everything(SEED_VALUE, workers=True)

    print(f"\n{'=' * 70}")
    print(f"QUICK PREDICTION FOR {ticker}")
    print(f"{'=' * 70}\n")

    data = fetch_stock_data(ticker, start_date="2020-01-01")
    data = add_technical_indicators(data)
    data = preprocess_data(data)

    training, validation, train_dataloader, val_dataloader = create_dataset(
        data,
        max_encoder_length=DEFAULT_ENCODER_LENGTH,
        max_prediction_length=days_ahead,
        batch_size=64,
    )

    model_path = f"models/{ticker}_optimized_model.ckpt"
    model = None
    if use_saved_model and os.path.exists(model_path):
        print(f"Loading saved model from {model_path}...")
        model = load_model(model_path)
        if model is None:
            print("Failed to load saved model, training new one...")

    if model is None:
        print("Training new model with default parameters...")
        default_params = {
            "hidden_size": 64,
            "attention_head_size": 4,
            "dropout": 0.1,
            "hidden_continuous_size": 32,
            "learning_rate": 0.003,
            "weight_decay": 1e-4,
            "batch_size": 64,
        }
        model, _, train_dataloader, val_dataloader = train_optimized_model(
            training, validation, default_params, max_epochs=80
        )
        save_model(model, model_path)

    predictions = predict_future(model, data, training, days_ahead=days_ahead)
    return predictions

# ============================================================================
# BATCH PREDICTION FOR MULTIPLE STOCKS
# ============================================================================
def batch_predict_multiple_stocks(tickers: List[str], days_ahead: int = DEFAULT_PREDICTION_LENGTH):
    """
    Predict multiple stocks at once for portfolio analysis.
    """
    print("\n" + "=" * 70)
    print("BATCH PREDICTION FOR MULTIPLE STOCKS")
    print("=" * 70 + "\n")

    all_predictions: Dict[str, pd.DataFrame] = {}
    summary: List[Dict[str, str]] = []

    for ticker in tickers:
        print(f"\n{'*' * 70}")
        print(f"Processing: {ticker}")
        print(f"{'*' * 70}")

        try:
            predictions = quick_predict(ticker, days_ahead=days_ahead, use_saved_model=True)
            all_predictions[ticker] = predictions

            last_price = predictions.attrs.get("last_close", np.nan)
            first_forecast = predictions["Predicted_Price"].iloc[0]
            final_price = predictions["Predicted_Price"].iloc[-1]

            if np.isnan(last_price):
                last_price = first_forecast

            change_pct = ((final_price - last_price) / last_price) * 100 if last_price else np.nan
            outlook = "📈 Bullish" if change_pct > 0 else "📉 Bearish"

            summary.append(
                {
                    "Ticker": ticker,
                    "Last_Close": f"₹{last_price:.2f}" if np.isfinite(last_price) else "N/A",
                    f"{days_ahead}d_Prediction": f"₹{final_price:.2f}",
                    "Expected_Change": f"{change_pct:+.2f}%" if np.isfinite(change_pct) else "N/A",
                    "Outlook": outlook,
                }
            )

        except Exception as exc:
            print(f"⚠ Error processing {ticker}: {exc}")
            summary.append(
                {
                    "Ticker": ticker,
                    "Last_Close": "N/A",
                    f"{days_ahead}d_Prediction": "N/A",
                    "Expected_Change": "N/A",
                    "Outlook": "❌ Error",
                }
            )

    print("\n" + "=" * 70)
    print("PORTFOLIO PREDICTION SUMMARY")
    print("=" * 70 + "\n")
    summary_df = pd.DataFrame(summary)
    print(summary_df.to_string(index=False))
    print("\n" + "=" * 70 + "\n")

    return all_predictions, summary_df

# ============================================================================
# COMPARE PREDICTIONS VS ACTUALS (Backtesting)
# ============================================================================
def backtest_model(
    model,
    data: pd.DataFrame,
    training: TimeSeriesDataSet,
    lookback_days: int = 30,
    prediction_horizon: int = 1,
):
    """
    Backtest the model on historical data using return forecasts and reconstructed prices.
    """
    print("\n" + "=" * 70)
    print("MODEL BACKTESTING")
    print("=" * 70 + "\n")

    results: List[Dict[str, float]] = []
    min_required_history = training.max_encoder_length
    start_idx = max(min_required_history, len(data) - lookback_days - prediction_horizon)

    for idx in range(start_idx, len(data) - prediction_horizon):
        historical = data.iloc[:idx].copy()
        if len(historical) < min_required_history:
            continue

        try:
            predict_dataset = TimeSeriesDataSet.from_dataset(
                training, historical, predict=True, stop_randomization=True
            )
            loader = predict_dataset.to_dataloader(train=False, batch_size=1, num_workers=0)
            prediction_output = model.predict(loader, mode="prediction", return_x=True)
            decoder_len = int(prediction_output.x["decoder_lengths"][0].item())
            if decoder_len <= 0:
                continue

            predicted_returns = prediction_output.output[0].detach().cpu().numpy()
            next_return = predicted_returns[0]
            last_close = historical["Close"].iloc[-1]
            predicted_price = last_close * np.exp(next_return)

            actual_row = data.iloc[idx]
            actual_price = actual_row["Close"]
            actual_return = actual_row["Log_Return"]
            error_price = predicted_price - actual_price
            error_return = next_return - actual_return

            results.append(
                {
                    "Date": actual_row["Date"],
                    "Predicted_Close": predicted_price,
                    "Actual_Close": actual_price,
                    "Predicted_Return": next_return,
                    "Actual_Return": actual_return,
                    "Price_Error": error_price,
                    "Return_Error": error_return,
                }
            )
        except Exception as exc:
            print(f"  ⚠ Backtest step skipped at index {idx}: {exc}")
            continue

    if not results:
        print("⚠ Insufficient data for backtesting")
        return None

    results_df = pd.DataFrame(results)
    results_df["Abs_Price_Error"] = results_df["Price_Error"].abs()
    results_df["Abs_Return_Error"] = results_df["Return_Error"].abs()
    results_df["Directional_Accuracy"] = (
        np.sign(results_df["Predicted_Return"]) == np.sign(results_df["Actual_Return"])
    ).astype(float)

    print(
        f"Backtest Period: {results_df['Date'].min().date()} to {results_df['Date'].max().date()}"
    )
    print(f"Number of Predictions: {len(results_df)}")
    print("\nBacktest Metrics:")
    print(f"  Price MAE:  ₹{results_df['Abs_Price_Error'].mean():.2f}")
    print(f"  Price RMSE: ₹{np.sqrt(np.mean(results_df['Price_Error']**2)):.2f}")
    print(f"  Return MAE: {results_df['Abs_Return_Error'].mean():.6f}")
    print(f"  Directional Accuracy: {results_df['Directional_Accuracy'].mean() * 100:.2f}%")

    plt.figure(figsize=(14, 6))
    plt.plot(results_df['Date'], results_df['Actual_Close'], label='Actual Close', color='blue', linewidth=2)
    plt.plot(results_df['Date'], results_df['Predicted_Close'], label='Predicted Close', color='red', linewidth=2, linestyle='--')
    plt.title('Backtest: Predicted vs Actual Prices', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Price (₹)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    return results_df

# ============================================================================
# USAGE EXAMPLES
# ============================================================================

# Example 1: Full training with optimization
if __name__ == "__main__":
    # RECOMMENDED: Skip optimization on first run to avoid compatibility issues
    # Set optimize=True after confirming the basic training works
    model, data, training, metrics, future_predictions, best_params = main(
        ticker="HDFCBANK.NS",
        start_date="2020-01-01",
        optimize=False,  # Set to True for hyperparameter optimization (takes longer)
        n_trials=20,     # Reduced from 30 for faster optimization
        max_epochs=100   # Reduced from 150 for faster initial training
    )
    
    print("\n" + "="*70)
    print("ADDITIONAL ANALYSIS OPTIONS")
    print("="*70)
    print("\n1. Quick Prediction (using saved model):")
    print("   predictions = quick_predict('HDFCBANK.NS', days_ahead=7, use_saved_model=True)")
    print("\n2. Batch Prediction for Portfolio:")
    print("   tickers = ['HDFCBANK.NS', 'RELIANCE.NS', 'TCS.NS', 'INFY.NS']")
    print("   all_preds, summary = batch_predict_multiple_stocks(tickers, days_ahead=7)")
    print("\n3. Backtest Model:")
    print("   backtest_results = backtest_model(model, data, training, lookback_days=30)")
    print("\n4. Enable Hyperparameter Optimization:")
    print("   # Once basic training works, enable optimization for better results")
    print("   model, data, training, metrics, future_predictions, best_params = main(")
    print("       ticker='HDFCBANK.NS',")
    print("       optimize=True,  # Enable optimization")
    print("       n_trials=20,    # Number of optimization trials")
    print("       max_epochs=150  # Extended training")
    print("   )")
    print("\n5. Try Different Stocks:")
    print("   # Indian Stocks: .NS suffix (NSE) or .BO (BSE)")
    print("   # US Stocks: Direct ticker (e.g., 'AAPL', 'TSLA', 'MSFT')")
    print("\n" + "="*70)
    print("\nIMPORTANT NOTES:")
    print("- First run with optimize=False to verify everything works")
    print("- Set optimize=True for better results (takes 15-30 mins)")
    print("- Model automatically saved for quick predictions later")
    print("- Use GPU if available for 10x faster training")
    print("="*70 + "\n")

# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

"""
QUICK START GUIDE:

1. FIRST TIME TRAINING (with optimization):
   -----------------------------------------
   model, data, training, metrics, future_predictions, best_params = main(
       ticker="HDFCBANK.NS",
       optimize=True,      # Find best hyperparameters
       n_trials=30,        # 30 optimization trials
       max_epochs=150      # Train for up to 150 epochs
   )

2. QUICK TRAINING (without optimization):
   ---------------------------------------
   model, data, training, metrics, future_predictions, best_params = main(
       ticker="HDFCBANK.NS",
       optimize=False,     # Skip optimization
       max_epochs=100      # Faster training
   )

3. QUICK PREDICTION (using saved model):
   -------------------------------------
   predictions = quick_predict('HDFCBANK.NS', days_ahead=7, use_saved_model=True)

4. PORTFOLIO ANALYSIS:
   -------------------
   tickers = ['HDFCBANK.NS', 'RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'ICICIBANK.NS']
   all_predictions, summary = batch_predict_multiple_stocks(tickers, days_ahead=7)

5. BACKTEST MODEL:
   ---------------
   backtest_results = backtest_model(model, data, training, lookback_days=30)


NOTES:
------
- First training with optimization takes longer but gives best results
- Use optimize=False for faster iterations once you find good parameters
- Saved models can be reused with quick_predict()
- GPU significantly speeds up training (automatically detected)
- Model checkpoints are saved in 'checkpoints/' directory
- TensorBoard logs available in 'lightning_logs/' directory
  (View with: tensorboard --logdir=lightning_logs)
"""
