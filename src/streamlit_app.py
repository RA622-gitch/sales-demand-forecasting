"""Interactive Streamlit dashboard for Retail Sales & Demand Forecasting.

Features:
  - Sidebar filters (Store, Category, Date range, Promo status)
  - KPI metrics (Total Forecasted Units, Estimated Revenue, Avg Demand, Rows)
  - Multi-tab analytics (14-Day Forecast Trend, Category/Store Breakdown, Promo Impact)
  - Live What-If Demand Simulator powered by the trained RandomForestRegressor
  - Filterable forecast table with CSV download

Run locally:  python -m streamlit run src/streamlit_app.py
Opens at:     http://localhost:8501
"""

from __future__ import annotations

import datetime as dt
import os

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src import database, extractor, output, processor, settings
from src.model import (
    Model,
    compare_models,
    evaluate_on_validation,
    get_feature_importance,
)

load_dotenv()

try:
    for _key, _val in st.secrets.items():
        os.environ.setdefault(_key, str(_val))
except Exception:
    pass

st.set_page_config(
    page_title=settings.DASHBOARD_TITLE,
    page_icon="📈",
    layout="wide",
)


@st.cache_resource
def _load_trained_model() -> Model | None:
    """Load the saved RandomForest pipeline once and cache it."""
    try:
        return Model.load()
    except Exception:
        return None


def main() -> None:
    st.title(f"📈 {settings.DASHBOARD_TITLE}")
    st.caption(settings.DASHBOARD_SUBTITLE)

    rows = database.load_recent_predictions(limit=1000)
    if not rows:
        _render_empty_state()
        return

    df = pd.DataFrame(rows)
    df["prediction"] = pd.to_numeric(df["prediction"], errors="coerce")
    if "unit_price" in df.columns:
        df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
        df["est_revenue"] = (df["prediction"] * df["unit_price"]).round(2)
    if "date" in df.columns:
        df["date_dt"] = pd.to_datetime(df["date"], errors="coerce").dt.date

    filtered_df = _render_sidebar_filters(df)

    _render_kpis(filtered_df)
    st.divider()

    tab_analytics, tab_simulator, tab_compare, tab_insights, tab_data = st.tabs(
        [
            "📊 Forecast & Analytics",
            "🎛️ Live What-If Simulator",
            "⚖️ Model Comparison",
            "🧠 Model Insights",
            "📋 Data & Export",
        ]
    )

    with tab_analytics:
        _render_analytics_tab(filtered_df)

    with tab_simulator:
        _render_simulator_tab(df)

    with tab_compare:
        _render_model_comparison_tab()

    with tab_insights:
        _render_model_insights_tab()

    with tab_data:
        _render_data_tab(filtered_df)


def _render_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render sidebar filter controls and return the filtered DataFrame."""
    st.sidebar.header("🔍 Filters")

    out = df.copy()

    if "store_id" in out.columns:
        stores = sorted(out["store_id"].dropna().unique().tolist())
        selected_stores = st.sidebar.multiselect("Store", stores, default=stores)
        if selected_stores:
            out = out[out["store_id"].isin(selected_stores)]

    if "category" in out.columns:
        categories = sorted(out["category"].dropna().unique().tolist())
        selected_cats = st.sidebar.multiselect("Category", categories, default=categories)
        if selected_cats:
            out = out[out["category"].isin(selected_cats)]

    if "date_dt" in out.columns and out["date_dt"].notna().any():
        min_d = out["date_dt"].min()
        max_d = out["date_dt"].max()
        if min_d < max_d:
            date_range = st.sidebar.date_input(
                "Forecast Date Range",
                value=(min_d, max_d),
                min_value=min_d,
                max_value=max_d,
            )
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start_d, end_d = date_range
                out = out[(out["date_dt"] >= start_d) & (out["date_dt"] <= end_d)]

    if "is_promo" in out.columns:
        promo_choice = st.sidebar.radio(
            "Promotion Status",
            ["All", "Promo Only", "Non-Promo Only"],
            index=0,
        )
        if promo_choice == "Promo Only":
            out = out[out["is_promo"] == 1]
        elif promo_choice == "Non-Promo Only":
            out = out[out["is_promo"] == 0]

    st.sidebar.divider()
    st.sidebar.info(f"Showing **{len(out)}** of **{len(df)}** forecast rows.")
    return out


def _render_kpis(df: pd.DataFrame) -> None:
    """Render top-level KPI metric cards."""
    if df.empty:
        st.warning("No rows match the selected filters.")
        return

    total_units = df["prediction"].sum()
    mean_units = df["prediction"].mean()
    total_rev = df["est_revenue"].sum() if "est_revenue" in df.columns else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Forecasted Units", f"{total_units:,.0f}")
    c2.metric("Estimated Revenue", f"₹{total_rev:,.0f}")
    c3.metric("Avg Units / Row", f"{mean_units:.1f}")
    c4.metric("Forecast Rows", f"{len(df):,}")


def _render_analytics_tab(df: pd.DataFrame) -> None:
    """Render interactive Plotly charts for trends, stores, categories, and promos."""
    if df.empty:
        st.info("Adjust filters in the sidebar to view charts.")
        return

    # 1. Daily forecast trend by store
    if "date" in df.columns and "store_id" in df.columns:
        daily = (
            df.groupby(["date", "store_id"], as_index=False)["prediction"]
            .sum()
            .sort_values("date")
        )
        fig_trend = px.line(
            daily,
            x="date",
            y="prediction",
            color="store_id",
            markers=True,
            title="Daily Forecasted Demand by Store",
            labels={"date": "Forecast Date", "prediction": "Predicted Units", "store_id": "Store"},
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    col_left, col_right = st.columns(2)

    # 2. Category vs Store breakdown
    with col_left:
        if "category" in df.columns and "store_id" in df.columns:
            cat_store = (
                df.groupby(["category", "store_id"], as_index=False)["prediction"]
                .sum()
            )
            fig_bar = px.bar(
                cat_store,
                x="category",
                y="prediction",
                color="store_id",
                barmode="group",
                title="Total Forecasted Units by Category & Store",
                labels={"prediction": "Predicted Units", "category": "Category"},
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # 3. Prediction distribution colored by category
    with col_right:
        color_col = "category" if "category" in df.columns else None
        fig_hist = px.histogram(
            df,
            x="prediction",
            color=color_col,
            nbins=25,
            title="Demand Distribution by Category",
            labels={"prediction": "Predicted Units"},
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # 4. Promo vs Non-Promo impact
    if "is_promo" in df.columns and "category" in df.columns:
        promo_df = df.copy()
        promo_df["Promo"] = promo_df["is_promo"].map({1: "Promo", 0: "Regular"})
        promo_agg = promo_df.groupby(["category", "Promo"], as_index=False)["prediction"].mean()
        fig_promo = px.bar(
            promo_agg,
            x="category",
            y="prediction",
            color="Promo",
            barmode="group",
            title="Average Demand Uplift: Promo vs Regular Days",
            labels={"prediction": "Avg Predicted Units"},
        )
        st.plotly_chart(fig_promo, use_container_width=True)


def _render_simulator_tab(df: pd.DataFrame) -> None:
    """Interactive What-If simulator that runs the trained RandomForest model live."""
    st.subheader("🎛️ What-If Demand Simulator")
    st.write("Adjust store, category, pricing, and promotion settings to predict demand live.")

    model = _load_trained_model()
    if model is None:
        st.error("Trained model not found at `data/model.joblib`. Run `python -m src.main train` first.")
        return

    stores = sorted(df["store_id"].dropna().unique().tolist()) if "store_id" in df.columns else ["Store_Mumbai"]
    categories = sorted(df["category"].dropna().unique().tolist()) if "category" in df.columns else ["Groceries"]

    col1, col2, col3 = st.columns(3)
    with col1:
        sim_store = st.selectbox("Store", stores)
        sim_cat = st.selectbox("Category", categories)
    with col2:
        sim_date = st.date_input("Target Date", value=dt.date(2026, 12, 25))
        default_price = float(df[df["category"] == sim_cat]["unit_price"].median()) if "unit_price" in df.columns else 50.0
        sim_price = st.slider("Unit Price (₹)", min_value=5.0, max_value=300.0, value=round(default_price, 1), step=1.0)
    with col3:
        sim_promo = st.toggle("Run Promotion?", value=True)
        sim_discount = st.slider("Discount (%)", min_value=0, max_value=50, value=15 if sim_promo else 0, step=5, disabled=not sim_promo)
        sim_holiday = st.toggle("Holiday / Festive Day?", value=False)

    effective_discount = float(sim_discount) if sim_promo else 0.0
    sample_row = pd.DataFrame(
        [
            {
                "date": sim_date.strftime("%Y-%m-%d"),
                "store_id": sim_store,
                "category": sim_cat,
                "unit_price": float(sim_price),
                "discount_pct": effective_discount,
                "is_promo": int(sim_promo),
                "holiday_flag": int(sim_holiday),
            }
        ]
    )

    X_sim = processor.preprocess_features(sample_row)
    pred_units = float(model.predict(X_sim)[0])
    est_rev = pred_units * sim_price

    cat_avg = float(df[df["category"] == sim_cat]["prediction"].mean()) if "category" in df.columns else pred_units
    delta_pct = ((pred_units - cat_avg) / cat_avg * 100.0) if cat_avg > 0 else 0.0

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Demand", f"{pred_units:.1f} units", delta=f"{delta_pct:+.1f}% vs {sim_cat} avg")
    m2.metric("Projected Revenue", f"₹{est_rev:,.0f}")
    m3.metric("Weekend?", "Yes" if sim_date.weekday() >= 5 else "No")


def _render_model_comparison_tab() -> None:
    """Benchmark multiple ML algorithms and allow activating the best model."""
    st.subheader("⚖️ Multi-Model Benchmark & Selection")
    st.write(
        "Compare `LinearRegression`, `Ridge`, `RandomForest`, `GradientBoosting` "
        "(plus `XGBoost` & `LightGBM` if installed) on the same validation split."
    )

    if st.button("🚀 Run Model Benchmark", type="primary"):
        with st.spinner("Training and evaluating models..."):
            raw_train = extractor.load_training_data()
            X, y = processor.preprocess(raw_train)
            results_df, fitted_models = compare_models(X, y)
            st.session_state["benchmark_results"] = results_df
            st.session_state["benchmark_models"] = fitted_models

    results_df = st.session_state.get("benchmark_results")
    fitted_models = st.session_state.get("benchmark_models")

    if results_df is None or fitted_models is None:
        st.info("Click **🚀 Run Model Benchmark** above to compare models.")
        return

    best_row = results_df.iloc[0]
    st.success(
        f"🏆 Best Model: **{best_row['Model']}** — "
        f"RMSE: `{best_row['RMSE']}` | MAE: `{best_row['MAE']}` | R²: `{best_row['R2']}`"
    )

    st.dataframe(results_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        err_melted = results_df.melt(
            id_vars="Model", value_vars=["MAE", "RMSE"], var_name="Metric", value_name="Error"
        )
        fig_err = px.bar(
            err_melted,
            x="Model",
            y="Error",
            color="Metric",
            barmode="group",
            title="Validation Error Comparison (Lower is Better)",
        )
        st.plotly_chart(fig_err, use_container_width=True)

    with c2:
        fig_r2 = px.bar(
            results_df,
            x="Model",
            y="R2",
            color="Model",
            title="R² Score Comparison (Higher is Better)",
        )
        fig_r2.update_layout(showlegend=False)
        st.plotly_chart(fig_r2, use_container_width=True)

    st.divider()
    st.subheader("Activate a Model for Live Forecasting")
    chosen_name = st.selectbox(
        "Choose model to save as active (`data/model.joblib`)",
        options=results_df["Model"].tolist(),
        index=0,
    )
    if st.button("💾 Save Selected Model & Refresh Forecast"):
        with st.spinner(f"Activating {chosen_name} and updating predictions..."):
            chosen_model = fitted_models[chosen_name]
            chosen_model.save()
            raw_inf = extractor.load_inference_data()
            X_inf = processor.preprocess_features(raw_inf)
            preds = chosen_model.predict(X_inf)
            rows = output.format_predictions(raw_inf, preds)
            database.save_predictions(rows)
            _load_trained_model.clear()
        st.success(f"✅ Activated **{chosen_name}** and refreshed {len(rows)} predictions!")
        st.rerun()


def _render_model_insights_tab() -> None:
    """Display feature importances and validation Actual vs Predicted diagnostics."""
    st.subheader("🧠 Model Insights & Explainability")
    model = _load_trained_model()
    if model is None:
        st.error("Trained model not found at `data/model.joblib`. Run `python -m src.main train` first.")
        return

    estimator_name = type(model._pipeline.named_steps["estimator"]).__name__
    st.caption(f"Active Model: **{estimator_name}** (`data/model.joblib`)")

    imp_df = get_feature_importance(model)

    raw_train = extractor.load_training_data()
    X, y = processor.preprocess(raw_train)
    metrics, eval_df = evaluate_on_validation(model, X, y)

    m1, m2, m3 = st.columns(3)
    m1.metric("Validation MAE", f"{metrics['mae']:.2f} units")
    m2.metric("Validation RMSE", f"{metrics['rmse']:.2f} units")
    m3.metric("Validation R²", f"{metrics['r2']:.4f}")

    st.divider()
    col_left, col_right = st.columns(2)

    with col_left:
        if not imp_df.empty:
            fig_imp = px.bar(
                imp_df.sort_values("Importance (%)", ascending=True),
                x="Importance (%)",
                y="Feature",
                orientation="h",
                color="Importance (%)",
                title="Feature Importance (% Contribution to Demand)",
            )
            fig_imp.update_layout(showlegend=False)
            st.plotly_chart(fig_imp, use_container_width=True)

            top3 = imp_df.head(3)
            drivers = ", ".join(
                f"**{r['Feature']}** ({r['Importance (%)']}%)"
                for _, r in top3.iterrows()
            )
            st.info(f"🔑 Top 3 Demand Drivers: {drivers}")
        else:
            st.info("Feature importance is not available for this estimator type.")

    with col_right:
        fig_val = px.scatter(
            eval_df,
            x="Actual",
            y="Predicted",
            opacity=0.65,
            title="Validation: Actual vs Predicted Units",
            labels={"Actual": "Actual Units Sold", "Predicted": "Predicted Units"},
        )
        max_val = float(max(eval_df["Actual"].max(), eval_df["Predicted"].max()))
        fig_val.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=max_val,
            y1=max_val,
            line=dict(color="red", dash="dash"),
        )
        st.plotly_chart(fig_val, use_container_width=True)


def _render_data_tab(df: pd.DataFrame) -> None:
    """Display filterable forecast table and CSV export button."""
    st.subheader("Forecast Data")
    display_cols = [c for c in df.columns if c != "date_dt"]
    st.dataframe(df[display_cols], use_container_width=True)

    csv_bytes = df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered Forecast (CSV)",
        data=csv_bytes,
        file_name="sales_demand_forecast.csv",
        mime="text/csv",
    )


def _render_empty_state() -> None:
    st.info(
        "No predictions stored yet. Train a model and run inference with:\n\n"
        "```\npython -m src.main train\npython -m src.main predict\n```\n\n"
        "Then refresh this page."
    )


if __name__ == "__main__":
    main()
