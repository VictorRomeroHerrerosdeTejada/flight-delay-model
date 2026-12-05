"""Data loading and dataset construction for the flight delay model."""
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = "https://raw.githubusercontent.com/machow/nycflights13-py/master/nycflights13/data/"
DATA = Path(__file__).resolve().parent.parent / "data"

CATEGORICAL = ["carrier", "origin", "dest", "hour", "weekday"]
NUMERIC = ["distance", "temp", "wind_speed", "precip", "visib"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "delayed"
WEATHER = ["temp", "wind_speed", "precip", "visib"]

# Only known after departure: using any of them would leak the answer into the model.
LEAKY = ["dep_time", "dep_delay", "arr_time", "arr_delay", "air_time"]


def load(name):
    """Read one nycflights13 table, downloading it to data/ the first time."""
    DATA.mkdir(exist_ok=True)
    path = DATA / name
    if not path.exists():
        urllib.request.urlretrieve(BASE + name, path)
    return pd.read_csv(path)


def build_dataset():
    """One row per flight that departed, with the features and the target.

    - Cancelled flights (no dep_delay) are dropped.
    - delayed = 1 if the flight left more than 15 minutes late, else 0.
    - weekday = day of the week of the flight (0 = Monday).
    - Weather at the origin airport at the scheduled hour, joined on (origin, time_hour).
      time_hour is in UTC, so it has no duplicates at the daylight-saving change.
    - wind_speed has one impossible value (> 1000 mph): set to NaN.

    Returns a DataFrame with columns: month, FEATURES..., TARGET.
    """
    flights = load("flights.csv.zip")
    weather = load("weather.csv")

    df = flights.dropna(subset=["dep_delay"]).copy()
    
    df[TARGET] = (df["dep_delay"] > 15).astype(int)
    
    df["weekday"] = pd.to_datetime(df[["year", "month", "day"]]).dt.dayofweek
    
    w = weather[["origin", "time_hour", *WEATHER]].copy()
    w.loc[w["wind_speed"] > 100, "wind_speed"] = np.nan
    df = df.merge(w, on=["origin", "time_hour"], how="left", validate="many_to_one")
    
    return df[["month", *FEATURES, TARGET]].reset_index(drop=True)
    

def temporal_split(df, last_train_month=9):
    """Train on January to last_train_month, test on the remaining months.

    Returns X_train, X_test, y_train, y_test (X with the FEATURES columns, y the TARGET).
    """
    df_train = df[df["month"] <= last_train_month]
    df_test = df[df["month"] > last_train_month]
    
    X_train = df_train[FEATURES]
    X_test = df_test[FEATURES]
    y_train = df_train[TARGET]
    y_test = df_test[TARGET]

    return X_train, X_test, y_train, y_test


def make_preprocessor():
    """Turn the raw features into a numeric matrix. Fit it on the training set only.

    - Categorical columns -> one-hot (one 0/1 column per category). Categories with fewer than
      1000 training flights are grouped into a single "infrequent" column, and categories never
      seen in training also go there (instead of raising an error).
    - Numeric columns -> fill missing values with the training median, then standardize.
    """
    categorical = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=1000, sparse_output=False)
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer([("cat", categorical, CATEGORICAL), ("num", numeric, NUMERIC)])
