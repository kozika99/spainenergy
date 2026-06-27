import pandas as pd
import numpy as np


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df["hour"] = df.index.hour
    df["dow"] = df.index.dayofweek
    df["month"] = df.index.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_peak"] = df["hour"].between(8, 20).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def add_lags(df: pd.DataFrame, target: str = "price_actual") -> pd.DataFrame:
    for lag in [24, 48, 168]:
        df[f"price_lag_{lag}h"] = df[target].shift(lag)
    df["price_mean_24h"] = df[target].shift(24).rolling(24).mean()
    df["price_std_24h"] = df[target].shift(24).rolling(24).std()
    df["price_min_24h"] = df[target].shift(24).rolling(24).min()
    df["price_max_24h"] = df[target].shift(24).rolling(24).max()
    return df


def add_generation_features(df: pd.DataFrame) -> pd.DataFrame:
    total_gen = (
        df["generation_solar"]
        + df["generation_wind_onshore"]
        + df["generation_nuclear"]
    )
    df["renewable_ratio"] = (
        (
            (df["generation_solar"] + df["generation_wind_onshore"])
            / total_gen.replace(0, np.nan)
        )
        .fillna(0)
        .clip(0, 1)
    )
    df["solar_surprise"] = df["generation_solar"] - df["forecast_solar_day_ahead"]
    df["supply_demand_gap"] = total_gen - df["total_load_actual"]
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_calendar(df)
    df = add_lags(df)
    df = add_generation_features(df)
    df = df.dropna()
    return df


FEATURE_COLS = [
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_peak",
    "dow",
    "generation_solar",
    "generation_wind_onshore",
    "generation_nuclear",
    "generation_fossil_gas",
    "forecast_solar_day_ahead",
    "forecast_wind_onshore_day_ahead",
    "renewable_ratio",
    "solar_surprise",
    "supply_demand_gap",
    "total_load_actual",
    "total_load_forecast",
    "temp",
    "wind_speed",
    "humidity",
    "price_lag_24h",
    "price_lag_48h",
    "price_lag_168h",
    "price_mean_24h",
    "price_std_24h",
    "price_min_24h",
    "price_max_24h",
]
TARGET = "price_actual"
