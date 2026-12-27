"""客戶 VIP 分類與訂單金額預測 Streamlit 應用程式。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from project02_core import (CATEGORY_CUSTOMER, NUMERIC_CUSTOMER, REG_CATEGORY,
                            REG_NUMERIC, integrated_data, load_model)

st.set_page_config(page_title="客戶與訂單預測", page_icon="📊", layout="wide")


@st.cache_data
def get_sales() -> pd.DataFrame:
    """快取整合明細，供資料概覽頁使用。"""
    return integrated_data()


def page_overview(sales: pd.DataFrame) -> None:
    """顯示整合資料狀態及營收圖表。"""
    st.header("資料概覽")
    st.caption("訂單明細已整合商品、訂單及客戶資料；營收為數量 × 成交單價 × (1 − 折扣)。")
    completed = sales.loc[sales.status.eq("completed")].copy()
    a, b, c, d = st.columns(4)
    a.metric("整合明細筆數", f"{len(sales):,}")
    b.metric("訂單數", f"{completed.order_id.nunique():,}")
    c.metric("客戶數", f"{completed.customer_id.nunique():,}")
    d.metric("完成訂單營收", f"${completed.revenue.sum():,.0f}")
    st.subheader("欄位缺值")
    missing = sales.isna().sum().rename("缺值筆數").to_frame()
    missing["缺值比例"] = sales.isna().mean()
    st.dataframe(missing.style.format({"缺值比例": "{:.1%}"}), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.subheader("每月營收")
        monthly = completed.assign(月份=completed.order_date.dt.to_period("M").astype(str)).groupby("月份").revenue.sum()
        st.bar_chart(monthly)
    with right:
        st.subheader("商品類別營收")
        st.bar_chart(completed.groupby("category").revenue.sum().sort_values(ascending=False))
    st.subheader("整合資料預覽")
    st.dataframe(sales.head(500), use_container_width=True)
    st.download_button("下載整合資料 CSV", sales.to_csv(index=False).encode("utf-8-sig"), "integrated_sales.csv", "text/csv")


def page_vip() -> None:
    """使用預先匯出的分類模型估計目前客戶屬於 VIP 的機率。"""
    st.header("VIP 分類預測")
    st.info("目標欄位為目前客戶分群是否為 VIP。原始資料沒有 VIP 升級歷史，因此這是目前 VIP 機率估計，不代表未來升級預測。")
    model_choice = st.selectbox("分類模型", ["羅吉斯迴歸", "隨機森林"])
    with st.form("vip_form"):
        left, right = st.columns(2)
        with left:
            orders = st.number_input("消費訂單數", min_value=0, value=5, step=1)
            total = st.number_input("累計消費金額", min_value=0.0, value=20000.0, step=1000.0)
        with right:
            average = st.number_input("平均訂單金額", min_value=0.0, value=4000.0, step=250.0)
            days = st.number_input("註冊天數", min_value=0, value=365, step=30)
        channel = st.selectbox("獲客管道", ["ads", "social", "organic", "email", "referral", "other"])
        city = st.selectbox("城市", ["Taipei", "New Taipei", "Taoyuan", "Taichung", "Tainan", "Kaohsiung", "Hsinchu", "other"])
        submitted = st.form_submit_button("預測 VIP 機率", type="primary")
    if submitted:
        model_name = "logistic_regression" if model_choice == "羅吉斯迴歸" else "random_forest_classifier"
        model = load_model(model_name)
        row = pd.DataFrame([{"消費訂單數": orders, "累計消費金額": total, "平均訂單金額": average,
                             "註冊天數": days, "獲客管道": channel, "城市": city}])[NUMERIC_CUSTOMER + CATEGORY_CUSTOMER]
        probability = float(model.predict_proba(row)[0, 1])
        st.metric("目前屬於 VIP 的預測機率", f"{probability:.1%}")
        st.progress(probability)


def page_order() -> None:
    """使用預先匯出的迴歸模型直接預測一筆訂單金額。"""
    st.header("訂單金額預測")
    st.caption("預測依客戶資料、日期及更早的完成訂單紀錄估計；沒有使用當筆商品明細，以免目標洩漏。")
    model_choice = st.selectbox("迴歸模型", ["隨機森林", "XGBoost"])
    with st.form("order_form"):
        left, right = st.columns(2)
        with left:
            month = st.selectbox("下單月份", list(range(1, 13)), index=5)
            weekday = st.selectbox("下單星期", ["週一", "週二", "週三", "週四", "週五", "週六", "週日"], index=2)
            signup_days = st.number_input("註冊天數", min_value=0, value=365, step=30)
        with right:
            history_count = st.number_input("過去完成訂單數", min_value=0, value=3, step=1)
            history_total = st.number_input("過去消費總額", min_value=0.0, value=12000.0, step=500.0)
            history_average = st.number_input("過去平均訂單金額", min_value=0.0, value=4000.0, step=250.0)
        city = st.selectbox("客戶城市", ["Taipei", "New Taipei", "Taoyuan", "Taichung", "Tainan", "Kaohsiung", "Hsinchu", "other"], key="order_city")
        channel = st.selectbox("獲客管道", ["ads", "social", "organic", "email", "referral", "other"], key="order_channel")
        segment = st.selectbox("客戶分群", ["new", "growth", "vip", "other"])
        submitted = st.form_submit_button("預測訂單金額", type="primary")
    if submitted:
        model_name = "random_forest_regressor" if model_choice == "隨機森林" else "xgboost_regressor"
        model = load_model(model_name)
        row = pd.DataFrame([{"月份": month, "星期": ["週一", "週二", "週三", "週四", "週五", "週六", "週日"].index(weekday),
                             "註冊天數": signup_days, "歷史訂單數": history_count, "歷史消費總額": history_total,
                             "歷史平均金額": history_average, "城市": city, "獲客管道": channel, "客戶分群": segment}])[REG_NUMERIC + REG_CATEGORY]
        prediction = max(0.0, float(model.predict(row)[0]))
        st.metric("預測訂單金額", f"${prediction:,.0f}")


def main() -> None:
    st.title("客戶與訂單預測")
    page = st.sidebar.radio("功能頁面", ["資料概覽", "VIP 分類預測", "訂單金額預測"])
    if st.sidebar.button("重新載入資料"):
        get_sales.clear()
        st.rerun()
    if page == "資料概覽":
        page_overview(get_sales())
    elif page == "VIP 分類預測":
        page_vip()
    else:
        page_order()


if __name__ == "__main__":
    main()
