"""
Shared setup used by every model: read the data, build the features, make the train/test split.
Nothing to run here; run_models.py imports it.

Three splits:
  official : the dataset's own split, 90 train days + 7 test days (city 5)
  70-30    : first 70% of city 5's days for training, last 30% for testing (split by DATE, not by row,
             so yesterday's values never leak from test into train)
  city14   : train on all of city 5, test on all of city 14 (no store dummies, the stores differ)
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

MAX_HOURS = 16             # 6:00-22:00 window -> y is 0..16; a full-day stockout is 16
TRAIN_CITY, TEST_CITY = 5, 14

NUM_COLS = ["y_lag1", "y_lag7mean", "sales_lag1", "discount_pct", "holiday_flag", "activity_flag",
            "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
# inflation parts (zero part, and full-day part in the ZMI models):
# recent stockout history, plus how often the product was out ALL day in the last 7 days
INFL_COLS = ["y_lag1", "y_lag7mean", "full_lag7share"]


def load_city(city):
    df = pd.read_parquet(f"data/city_{city}.parquet")
    if df.empty:
        raise ValueError(f"No rows for city {city}")
    if df["y"].max() < MAX_HOURS:
        raise ValueError(f"data/city_{city}.parquet has y up to {df['y'].max()} only, so it is the OLD "
                         f"8:00-20:00 file. Run  python load_data.py  first to rebuild it for 6:00-22:00.")
    return df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)


def add_features(df):
    """Everything is from yesterday or earlier, so it is known on the morning we restock."""
    g = df.groupby(["store_id", "product_id"])
    df["y_lag1"] = g["y"].shift(1)                                            # stockout hours yesterday
    df["y_lag7mean"] = g["y"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    df["full"] = (df["y"] == MAX_HOURS).astype(float)                         # out of stock all day?
    df["full_lag7share"] = g["full"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    df["sales_lag1"] = g["sale_amount"].shift(1)                              # units sold yesterday
    df["discount_pct"] = 1 - df["discount"]                                   # 0 = full price
    df["dow"] = df["dt"].dt.day_of_week
    return df.dropna(subset=["y_lag1", "sales_lag1"]).reset_index(drop=True)


def get_split(name):
    """Return (train, test) data frames with features."""
    if name == "city14":
        train = add_features(load_city(TRAIN_CITY))
        test = add_features(load_city(TEST_CITY))
        return train, test
    df = add_features(load_city(TRAIN_CITY))
    if name == "official":
        return df[df["split"] == "train"].copy(), df[df["split"] == "eval"].copy()
    if name == "70-30":
        days = np.sort(df["dt"].unique())
        cut = days[int(round(0.7 * len(days))) - 1]          # last training day
        return df[df["dt"] <= cut].copy(), df[df["dt"] > cut].copy()
    raise ValueError(f"unknown split {name}")


def build_matrices(train, test, use_store):
    """Count-model matrix X and inflation matrix Z. Dummies come from the TRAIN data and are
    copied onto the test data (a category the train data never saw just gets all zeros)."""
    cat_cols = ["dow", "first_category_id"] + (["store_id"] if use_store else [])

    def dummies(df):
        return pd.get_dummies(df[cat_cols].astype(str), dtype=float)

    # one level of each category is the reference and gets no column (otherwise the dummies
    # plus the intercept are perfectly collinear)
    reference = [f"{cc}_{sorted(train[cc].astype(str).unique())[0]}" for cc in cat_cols]
    d_tr = dummies(train).drop(columns=reference)
    X_tr = pd.concat([train[NUM_COLS], d_tr], axis=1)
    X_tr = X_tr.loc[:, X_tr.nunique() > 1]                    # drop columns that never change
    X_te = pd.concat([test[NUM_COLS], dummies(test)], axis=1).reindex(columns=X_tr.columns, fill_value=0.0)
    X_tr, X_te = sm.add_constant(X_tr, has_constant="add"), sm.add_constant(X_te, has_constant="add")
    Z_tr = sm.add_constant(train[INFL_COLS], has_constant="add")
    Z_te = sm.add_constant(test[INFL_COLS], has_constant="add")
    return X_tr, X_te, Z_tr, Z_te
