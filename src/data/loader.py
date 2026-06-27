import pandas as pd


def load_energy(path: str = "data/raw/energy_dataset.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["time"], index_col="time")
    df = df.sort_index()
    df = df.interpolate(method="time")
    gen_cols = [c for c in df.columns if c.startswith("generation_")]
    df[gen_cols] = df[gen_cols].clip(lower=0)
    return df


def load_weather(path: str = "data/raw/weather_features.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["dt_iso"])
    df = df.rename(columns={"dt_iso": "time"})
    # Remove timezone info so timestamps align with energy index
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    numeric = df.select_dtypes("number").columns.tolist()
    df = df.groupby("time")[numeric].mean().reset_index()
    df = df.set_index("time").sort_index()
    return df


def build_merged(
    energy_path: str = "data/raw/energy_dataset.csv",
    weather_path: str = "data/raw/weather_features.csv",
) -> pd.DataFrame:
    energy = load_energy(energy_path)
    weather = load_weather(weather_path)
    df = energy.join(weather, how="left")
    df = df.dropna(subset=["price_actual"])
    return df
