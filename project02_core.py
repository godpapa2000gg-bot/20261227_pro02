"""專案二的資料整合、特徵工程與預訓練模型工具。"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
NUMERIC_CUSTOMER = ["消費訂單數", "累計消費金額", "平均訂單金額", "註冊天數"]
CATEGORY_CUSTOMER = ["獲客管道", "城市"]
REG_NUMERIC = ["月份", "星期", "註冊天數", "歷史訂單數", "歷史消費總額", "歷史平均金額"]
REG_CATEGORY = ["城市", "獲客管道", "客戶分群"]


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """讀取並檢查四張原始 CSV 表。"""
    customers = pd.read_csv(RAW_DIR / "customers.csv", parse_dates=["signup_date"])
    orders = pd.read_csv(RAW_DIR / "orders.csv", parse_dates=["order_date"])
    items = pd.read_csv(RAW_DIR / "order_items.csv")
    products = pd.read_csv(RAW_DIR / "products.csv")
    for frame, key, name in [(customers, "customer_id", "customers"), (orders, "order_id", "orders"), (products, "product_id", "products")]:
        if frame[key].isna().any() or frame[key].duplicated().any():
            raise ValueError(f"{name}.{key} 有空值或重複值")
    if not set(orders.customer_id).issubset(set(customers.customer_id)):
        raise ValueError("orders 有找不到對應客戶的 customer_id")
    if not set(items.product_id).issubset(set(products.product_id)) or not set(items.order_id).issubset(set(orders.order_id)):
        raise ValueError("order_items 有找不到對應的訂單或商品")
    if (items["quantity"] <= 0).any() or (items["unit_price"] < 0).any() or (~items["discount_rate"].between(0, 1)).any():
        raise ValueError("訂單明細數量、單價或折扣比例不合理")
    return customers, orders, items, products


def integrated_data() -> pd.DataFrame:
    """整合訂單明細、商品、訂單與客戶，計算每筆明細營收。"""
    customers, orders, items, products = load_tables()
    return (items.merge(products[["product_id", "category"]], on="product_id", validate="many_to_one")
            .merge(orders, on="order_id", validate="many_to_one")
            .merge(customers, on="customer_id", validate="many_to_one")
            .assign(revenue=lambda x: x.quantity * x.unit_price * (1 - x.discount_rate)))


def customer_features(as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """整理客戶層級特徵；VIP 標籤依資料中的目前 segment 定義。"""
    customers, orders, items, _ = load_tables()
    totals = items.assign(amount=items.quantity * items.unit_price * (1 - items.discount_rate)).groupby("order_id").amount.sum()
    completed = orders.loc[orders.status.eq("completed")].copy()
    completed["amount"] = completed.order_id.map(totals)
    stats = completed.groupby("customer_id").amount.agg(消費訂單數="count", 累計消費金額="sum", 平均訂單金額="mean")
    result = customers.merge(stats, on="customer_id", how="left")
    result[["消費訂單數", "累計消費金額", "平均訂單金額"]] = result[["消費訂單數", "累計消費金額", "平均訂單金額"]].fillna(0)
    as_of = as_of or orders.order_date.max()
    result["註冊天數"] = (as_of - result.signup_date).dt.days.clip(lower=0)
    result["VIP"] = result.segment.eq("vip").astype(int)
    return result.rename(columns={"acquisition_channel": "獲客管道", "city": "城市"})


def order_training_data() -> pd.DataFrame:
    """建立完成訂單資料，僅使用下單前可取得的客戶與歷史消費特徵。"""
    customers, orders, items, _ = load_tables()
    amounts = items.assign(amount=items.quantity * items.unit_price * (1 - items.discount_rate)).groupby("order_id").amount.sum()
    frame = orders.loc[orders.status.eq("completed")].copy()
    frame["訂單金額"] = frame.order_id.map(amounts)
    frame = frame.merge(customers, on="customer_id", validate="many_to_one").sort_values(["order_date", "order_id"])
    frame["月份"] = frame.order_date.dt.month
    frame["星期"] = frame.order_date.dt.dayofweek
    frame["註冊天數"] = (frame.order_date - frame.signup_date).dt.days.clip(lower=0)
    frame["歷史訂單數"] = frame.groupby("customer_id").cumcount()
    frame["歷史消費總額"] = frame.groupby("customer_id")["訂單金額"].transform(lambda s: s.shift().fillna(0).cumsum())
    frame["歷史平均金額"] = frame["歷史消費總額"] / frame["歷史訂單數"].replace(0, np.nan)
    frame["歷史平均金額"] = frame["歷史平均金額"].fillna(0)
    return frame.rename(columns={"city": "城市", "acquisition_channel": "獲客管道", "segment": "客戶分群"})


def _pipeline(model, numeric: list[str], categorical: list[str], scale: bool = False) -> Pipeline:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    prep = ColumnTransformer([("num", Pipeline(num_steps), numeric),
                              ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                                ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)])
    return Pipeline([("prep", prep), ("model", model)])


def train_and_save_models() -> dict[str, str]:
    """以全量資料預訓練四個模型，存成可直接載入的 joblib。"""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    customers = customer_features()
    Xc, yc = customers[NUMERIC_CUSTOMER + CATEGORY_CUSTOMER], customers["VIP"]
    classifiers = {
        "logistic_regression": _pipeline(LogisticRegression(max_iter=1200, class_weight="balanced", random_state=42), NUMERIC_CUSTOMER, CATEGORY_CUSTOMER, True),
        "random_forest_classifier": _pipeline(RandomForestClassifier(n_estimators=240, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1), NUMERIC_CUSTOMER, CATEGORY_CUSTOMER),
    }
    for model in classifiers.values():
        model.fit(Xc, yc)
    orders = order_training_data()
    Xr, yr = orders[REG_NUMERIC + REG_CATEGORY], orders["訂單金額"]
    regressors = {
        # 限制樹深可大幅縮小 joblib 檔案，也降低部署時的載入成本。
        "random_forest_regressor": _pipeline(RandomForestRegressor(n_estimators=120, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1), REG_NUMERIC, REG_CATEGORY),
        "xgboost_regressor": _pipeline(XGBRegressor(n_estimators=260, max_depth=5, learning_rate=0.06, subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror", random_state=42, n_jobs=-1), REG_NUMERIC, REG_CATEGORY),
    }
    for model in regressors.values():
        model.fit(Xr, yr)
    for name, model in {**classifiers, **regressors}.items():
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
    return {name: str(MODEL_DIR / f"{name}.joblib") for name in {**classifiers, **regressors}}


def load_model(name: str):
    """載入已預先訓練並匯出的模型。"""
    path = MODEL_DIR / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path.name}，請先執行 python train_project02.py")
    return joblib.load(path)
