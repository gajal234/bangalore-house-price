import numpy as np
import pandas as pd
import pickle
from category_encoders import TargetEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
import optuna


df = pd.read_csv("Projects/Bengaluru_House_Data.csv")

df = df.drop(columns=["society"], errors='ignore')

col = [c for c in df.columns if df[c].isnull().mean() < 0.05]
df = df[col].dropna()

def convert_sqft(x):
    try:
        if '-' in x:
            p = x.split('-')
            return (float(p[0]) + float(p[1])) / 2
        return float(x)
    except:
        return np.nan

df['total_sqft'] = df['total_sqft'].apply(convert_sqft)
df = df.dropna(subset=["total_sqft"])

df["bhk"] = df["size"].str.extract(r'(\d+)').astype(float)
df = df.drop("size", axis=1)

df["price_per_sqft"] = df["price"] * 100000 / df["total_sqft"]


cat_cols = ["location", "availability", "area_type"]
num_cols = ["total_sqft", "bath", "bhk", "price_per_sqft"]

def cap_outliers(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = np.clip(df[col], lower, upper)

for c in num_cols:
    cap_outliers(df, c)

encoder = TargetEncoder(cols=cat_cols)
encoder.fit(df[cat_cols], df["price"])

df_enc = df.copy()
df_enc[cat_cols] = encoder.transform(df[cat_cols])

final_features = num_cols + cat_cols

X = df_enc[final_features]
y = df_enc["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
        "max_depth": trial.suggest_int("max_depth", 3, 15),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "reg_alpha": trial.suggest_float("reg_alpha", 0, 10),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 10),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "tree_method": "hist"
    }

    model = XGBRegressor(**params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    return -r2_score(y_test, y_pred)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=50, show_progress_bar=True)

best_params = study.best_params
final_model = XGBRegressor(**best_params, tree_method="hist")
final_model.fit(X_train, y_train)

pickle.dump(final_model, open("D:/ML/Projects/pkl_file/xgb_model.pkl", "wb"))
pickle.dump(scaler, open("D:/ML/Projects/pkl_file/scaler.pkl", "wb"))
pickle.dump(encoder, open("D:/ML/Projects/pkl_file/encoder.pkl", "wb"))
pickle.dump(final_features, open("D:/ML/Projects/pkl_file/features.pkl", "wb"))

pickle.dump(df["location"].unique().tolist(), open("D:/ML/Projects/pkl_file/unique_location.pkl", "wb"))
pickle.dump(df["availability"].unique().tolist(), open("D:/ML/Projects/pkl_file/unique_availability.pkl", "wb"))
pickle.dump(df["area_type"].unique().tolist(), open("D:/ML/Projects/pkl_file/unique_area_type.pkl", "wb"))
