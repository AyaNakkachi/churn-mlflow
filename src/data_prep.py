from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

def load_data(data_path=DATA_PATH):
    df = pd.read_csv(data_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0
    df = df.drop(columns=["customerID"], errors="ignore")
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    if df["Churn"].isna().any():
        raise ValueError("Valeurs inattendues dans Churn")
    return df

def get_train_test(data_path=DATA_PATH):
    df = load_data(data_path)
    X, y = df.drop(columns="Churn"), df["Churn"].astype(int)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def build_preprocessor():
    X = load_data().drop(columns="Churn")
    cat = [c for c in X.columns if c not in NUMERIC_FEATURES]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num_pipe, NUMERIC_FEATURES),
                              ("cat", cat_pipe, cat)])
