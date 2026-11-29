
import os
import re
import streamlit as st
import pandas as pd
import numpy as np
import geopandas as gpd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Bangladesh Climate Analytics",
    page_icon="🌦️",
    layout="wide"
)

BASE = "/content/drive/MyDrive/Future_Climate_Dataset/Processed"

ASSET_DIR = os.path.join(BASE, "Dashboard_Assets")

HISTORICAL_PATH = (
    "/content/drive/MyDrive/GEE_Exports/Thesis Dataset/"
    "Bangladesh_Hybrid_Climate_Dataset_2015_2025_Final.csv"
)

PREDICTION_PATH = os.path.join(
    ASSET_DIR, "Dashboard_Latest_Rainfall_Predictions.csv"
)

CSI_PATH = os.path.join(
    BASE, "Monthly_Climate_Stress_Classified_2015_2025.csv"
)

FUTURE_PATH = os.path.join(
    BASE, "Bangladesh_Future_Climate_Master_2026_2035.csv"
)

COMPARISON_PATH = os.path.join(
    BASE, "Final_Technical_Documentation",
    "Final_Updated_Model_Comparison.csv"
)

SHAPE_PATH = (
    "/content/drive/MyDrive/GEE_Exports/"
    "Bangladesh_64_Districts_Fixed.shp"
)

PREDICTION_FILES = {
    "Log District XGBoost": os.path.join(
        BASE, "Log_XGBoost_Analysis",
        "Log_District_XGBoost_Test_Predictions.csv"
    ),
    "1D-CNN": os.path.join(
        BASE, "CNN_Analysis", "CNN_Test_Predictions.csv"
    ),
    "LSTM": os.path.join(
        BASE, "LSTM_Analysis", "LSTM_Test_Predictions.csv"
    ),
    "CNN-LSTM": os.path.join(
        BASE, "CNN_LSTM_Analysis",
        "CNN_LSTM_Test_Predictions.csv"
    ),
    "CNN-LSTM-XGBoost Hybrid": os.path.join(
        BASE, "Hybrid_Analysis",
        "CNN_LSTM_XGBoost_Hybrid_Predictions.csv"
    )
}

def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

@st.cache_data
def load_data():
    historical = pd.read_csv(HISTORICAL_PATH)
    predictions = pd.read_csv(PREDICTION_PATH)
    future = pd.read_csv(FUTURE_PATH)
    comparison = pd.read_csv(COMPARISON_PATH)
    shape = gpd.read_file(SHAPE_PATH)

    historical["District_Key"] = historical["District"].map(
        normalize_name
    )
    predictions["District_Key"] = predictions["District"].map(
        normalize_name
    )
    future["District_Key"] = future["ADM2_NAME"].map(
        normalize_name
    )
    shape["District_Key"] = shape["GAUL2_NAME"].map(
        normalize_name
    )

    shape = shape.to_crs("EPSG:4326")

    return historical, predictions, future, comparison, shape

try:
    historical, predictions, future, comparison, shape = load_data()
except Exception as e:
    st.error("Unable to load dashboard data.")
    st.exception(e)
    st.stop()

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

st.sidebar.title("🌦️ Climate Analytics")

pages = [
    "Overview",
    "Rainfall Prediction",
    "Historical Analysis",
    "Future Projection",
    "Model Performance",
    "District Climate Map",
    "Climate Stress Monitoring",
    "Actual vs Predicted"
]

page = st.sidebar.radio("Navigation", pages)

st.sidebar.markdown("---")
st.sidebar.caption("Bangladesh | 64 Districts")
st.sidebar.caption("Research Prototype")

# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------

st.title("🇧🇩 Bangladesh Climate Analytics Dashboard")

st.caption(
    "Historical Climate Analysis | Machine Learning Rainfall "
    "Estimates | CMIP6 Future Climate Projections"
)

# ------------------------------------------------------------
# OVERVIEW
# ------------------------------------------------------------

if page == "Overview":

    st.subheader("Research Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Districts", historical["District"].nunique())
    c2.metric("Historical Period", "2015–2025")
    c3.metric("Future Period", "2026–2035")
    c4.metric("Prediction Records", len(predictions))

    st.info(
        "This dashboard integrates historical environmental data, "
        "machine-learning rainfall estimates and CMIP6 projections."
    )

    annual = historical.groupby("Year")["Rainfall_mm"].mean()

    st.subheader("Historical Rainfall Trend")
    st.line_chart(annual)

    a, b = st.columns(2)

    with a:
        st.markdown("### Historical Machine Learning")
        st.write(
            "Next-month rainfall estimation using historical "
            "climate observations and machine-learning models."
        )

    with b:
        st.markdown("### Future Climate Projection")
        st.write(
            "Future climate scenario analysis using three CMIP6 "
            "models under SSP245 and SSP585."
        )

    st.subheader("Research Scope")
    st.write(
        "- Historical environmental observations: 2015–2025\n"
        "- Next-month rainfall estimation using machine learning\n"
        "- CMIP6 scenario projections: 2026–2035\n"
        "- District-level environmental analysis"
    )

# ------------------------------------------------------------
# RAINFALL PREDICTION
# ------------------------------------------------------------

elif page == "Rainfall Prediction":

    st.subheader("District-wise Next-Month Rainfall Estimate")

    districts = sorted(predictions["District"].unique())

    selected = st.selectbox("Select District", districts)

    row = predictions[
        predictions["District"] == selected
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Estimated Rainfall",
        f"{row['Predicted_Rainfall_mm']:.2f} mm"
    )

    c2.metric(
        "Target Period",
        f"{int(row['Target_Year'])}-{int(row['Target_Month']):02d}"
    )

    c3.metric(
        "Last Observed Rainfall",
        f"{row['Last_Observed_Rainfall_mm']:.2f} mm"
    )

    st.warning(
        "These are model-generated January 2026 estimates based on "
        "historical data ending in December 2025. They are not live "
        "weather forecasts or observed rainfall."
    )

    display = predictions[
        [
            "District", "Target_Year", "Target_Month",
            "Predicted_Rainfall_mm"
        ]
    ].sort_values("Predicted_Rainfall_mm", ascending=False)

    st.subheader("All District Estimates")
    st.dataframe(display, use_container_width=True, hide_index=True)

    st.subheader("District-wise Estimate Comparison")
    st.bar_chart(display.set_index("District")["Predicted_Rainfall_mm"])

    st.download_button(
        "Download District Predictions CSV",
        display.to_csv(index=False),
        "district_rainfall_estimates.csv",
        "text/csv"
    )

# ------------------------------------------------------------
# HISTORICAL ANALYSIS
# ------------------------------------------------------------

elif page == "Historical Analysis":

    st.subheader("Historical Climate Analysis (2015–2025)")

    districts = ["All Districts"] + sorted(
        historical["District"].unique()
    )

    selected = st.selectbox("Select District", districts)

    if selected == "All Districts":
        data = historical.copy()
    else:
        data = historical[
            historical["District"] == selected
        ].copy()

    variables = [
        "Rainfall_mm", "Temperature_C", "Humidity_Percent"
    ]

    variable = st.selectbox("Choose Climate Variable", variables)

    annual = data.groupby("Year")[variable].mean()

    st.markdown("### Annual Climate Trend")
    st.line_chart(annual)

    st.markdown("### Monthly Rainfall Pattern")
    monthly = data.groupby("Month")["Rainfall_mm"].mean()
    st.bar_chart(monthly)

    st.markdown("### Historical Climate Data")
    st.dataframe(data.head(100), use_container_width=True)

    st.download_button(
        "Download Historical Data CSV",
        data.to_csv(index=False),
        "historical_climate_data.csv",
        "text/csv"
    )

# ------------------------------------------------------------
# FUTURE PROJECTION + SSP COMPARISON
# ------------------------------------------------------------

elif page == "Future Projection":

    # ========================================================
    # MONTHLY PROJECTION EXPLORER
    # ========================================================

    st.markdown("---")
    st.subheader("MONTHLY PROJECTION EXPLORER")

    st.write(
        "Explore district-level monthly rainfall projections "
        "from CMIP6 climate models."
    )

    monthly_future_path = (
        "/content/drive/MyDrive/Future_Climate_Dataset/"
        "Processed/Bangladesh_Future_Climate_Master_2026_2035.csv"
    )

    monthly_df = pd.read_csv(monthly_future_path)

    required_columns = [
        "ADM2_NAME", "Year", "Month",
        "Rainfall_mm", "Scenario", "Model"
    ]

    missing_columns = [
        c for c in required_columns if c not in monthly_df.columns
    ]

    if missing_columns:
        st.error(
            f"Required columns missing: {missing_columns}"
        )
    else:
        monthly_df["Year"] = pd.to_numeric(
            monthly_df["Year"], errors="coerce"
        )

        monthly_df["Month"] = pd.to_numeric(
            monthly_df["Month"], errors="coerce"
        )

        monthly_df["Rainfall_mm"] = pd.to_numeric(
            monthly_df["Rainfall_mm"], errors="coerce"
        )

        monthly_df = monthly_df.dropna(
            subset=required_columns
        )

        monthly_df["Year"] = monthly_df["Year"].astype(int)
        monthly_df["Month"] = monthly_df["Month"].astype(int)

        month_names = {
            1: "January", 2: "February", 3: "March",
            4: "April", 5: "May", 6: "June",
            7: "July", 8: "August", 9: "September",
            10: "October", 11: "November", 12: "December"
        }

        districts = sorted(
            monthly_df["ADM2_NAME"].astype(str).unique()
        )

        scenarios = sorted(
            monthly_df["Scenario"].astype(str).unique()
        )

        models = sorted(
            monthly_df["Model"].astype(str).unique()
        )

        st.markdown("### Select Projection Parameters")

        c1, c2 = st.columns(2)

        with c1:
            default_district = (
                districts.index("Bagerhat")
                if "Bagerhat" in districts else 0
            )

            selected_district = st.selectbox(
                "Select District",
                districts,
                index=default_district,
                key="monthly_district"
            )

            selected_year = st.selectbox(
                "Select Year",
                sorted(monthly_df["Year"].unique()),
                index=sorted(
                    monthly_df["Year"].unique()
                ).index(2030)
                if 2030 in monthly_df["Year"].unique()
                else 0,
                key="monthly_year"
            )

        with c2:
            selected_month = st.selectbox(
                "Select Month",
                list(month_names.keys()),
                index=5,
                format_func=lambda x: month_names[x],
                key="monthly_month"
            )

            selected_scenario = st.selectbox(
                "Select Scenario",
                scenarios,
                index=scenarios.index("ssp245")
                if "ssp245" in scenarios else 0,
                key="monthly_scenario"
            )

        selected_model = st.selectbox(
            "Select Climate Model",
            ["All Models (Comparison)"] + models,
            key="monthly_model"
        )

        # Filter selected district, year, month and scenario
        selected_data = monthly_df[
            (monthly_df["ADM2_NAME"] == selected_district) &
            (monthly_df["Year"] == selected_year) &
            (monthly_df["Month"] == selected_month) &
            (monthly_df["Scenario"] == selected_scenario)
        ].copy()

        if selected_model != "All Models (Comparison)":
            selected_data = selected_data[
                selected_data["Model"] == selected_model
            ]

        st.markdown("---")

        st.markdown(
            f"### Rainfall Projection: {selected_district}"
        )

        st.caption(
            f"{month_names[selected_month]} {selected_year} "
            f"| Scenario: {selected_scenario.upper()}"
        )

        if selected_data.empty:
            st.warning(
                "No projection data found for this selection."
            )
        else:
            if selected_model == "All Models (Comparison)":

                model_summary = (
                    selected_data.groupby("Model", as_index=False)
                    ["Rainfall_mm"].mean()
                    .sort_values("Model")
                )

                st.markdown("#### Model-wise Monthly Rainfall")

                st.dataframe(
                    model_summary.rename(columns={
                        "Model": "Climate Model",
                        "Rainfall_mm": "Projected Rainfall (mm)"
                    }).round(2),
                    use_container_width=True,
                    hide_index=True
                )

                multi_model_mean = model_summary[
                    "Rainfall_mm"
                ].mean()

                st.metric(
                    "Multi-Model Mean Rainfall",
                    f"{multi_model_mean:.2f} mm"
                )

                st.caption(
                    "Multi-model mean is the arithmetic average "
                    "of the available GCM model values. It is a "
                    "summary, not a guaranteed future observation."
                )

                st.bar_chart(
                    model_summary.set_index("Model")[
                        "Rainfall_mm"
                    ]
                )

            else:
                rainfall_value = selected_data[
                    "Rainfall_mm"
                ].mean()

                st.metric(
                    "Projected Monthly Rainfall",
                    f"{rainfall_value:.2f} mm"
                )

                st.write(
                    f"Climate Model: **{selected_model}**"
                )

            st.markdown("#### Selected Projection Records")

            display_columns = [
                "ADM2_NAME", "Year", "Month",
                "Scenario", "Model", "Rainfall_mm"
            ]

            st.dataframe(
                selected_data[display_columns].round(3),
                use_container_width=True,
                hide_index=True
            )

            csv_data = selected_data[
                display_columns
            ].to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Monthly Projection CSV",
                data=csv_data,
                file_name=(
                    f"{selected_district}_{selected_year}_"
                    f"{selected_month}_{selected_scenario}.csv"
                ),
                mime="text/csv"
            )

        st.info(
            "Scientific note: These values are CMIP6 scenario-based "
            "climate projections, not operational weather forecasts "
            "or guaranteed future rainfall."
        )


    st.subheader("CMIP6 Future Climate Projection (2026–2035)")

    districts = sorted(future["ADM2_NAME"].dropna().unique())

    selected_district = st.selectbox(
        "Select District", districts
    )

    variable = st.selectbox(
        "Choose Climate Variable",
        ["Rainfall_mm", "Temperature_C", "Humidity_Percent"]
    )

    st.markdown("### SSP245 vs SSP585 Scenario Comparison")

    district_data = future[
        future["ADM2_NAME"] == selected_district
    ].copy()

    scenario_data = (
        district_data.groupby(
            ["Year", "Scenario"]
        )[variable].mean().reset_index()
    )

    fig = px.line(
        scenario_data,
        x="Year",
        y=variable,
        color="Scenario",
        markers=True,
        title=f"{variable} Projection: {selected_district}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Each scenario value is the mean across the three selected "
        "CMIP6 models. These are scenario-based projections, not "
        "deterministic weather forecasts."
    )

    st.markdown("### Individual Scenario and Model")

    scenario = st.selectbox(
        "Select Scenario", sorted(future["Scenario"].unique())
    )

    model_options = ["Ensemble Average"] + sorted(
        future["Model"].unique()
    )

    model = st.selectbox("Select Climate Model", model_options)

    data = future[
        (future["ADM2_NAME"] == selected_district) &
        (future["Scenario"] == scenario)
    ].copy()

    if model != "Ensemble Average":
        data = data[data["Model"] == model]

    annual = data.groupby("Year")[
        ["Rainfall_mm", "Temperature_C", "Humidity_Percent"]
    ].mean()

    st.line_chart(annual[[variable]])

    st.dataframe(data.head(100), use_container_width=True)

    st.download_button(
        "Download Future Projection CSV",
        data.to_csv(index=False),
        "future_climate_projection.csv",
        "text/csv"
    )

# ------------------------------------------------------------

    # ------------------------------------------------------------
    # FUTURE CLIMATE STRESS EXPLORER
    # ------------------------------------------------------------
    st.markdown("---")
    st.subheader("Future Climate Stress Explorer")

    st.info(
        "Future-relative projected stress categories for 2026-2035. "
        "Low, Medium and High are relative categories, not official "
        "disaster warnings or validated hazard levels."
    )

    @st.cache_data
    def load_future_fcsi(path):
        return pd.read_csv(path)

    fcsi = load_future_fcsi(
        "/content/drive/MyDrive/Future_Climate_Dataset/Processed/"
        "Future_Climate_Stress_Index_2026_2035.csv"
    )

    fcsi["Year"] = fcsi["Year"].astype(int)
    fcsi["Month"] = fcsi["Month"].astype(int)

    low_threshold = float(fcsi["FCSI_Low_Threshold"].iloc[0])
    high_threshold = float(fcsi["FCSI_High_Threshold"].iloc[0])

    # Selectors
    fcsi_col1, fcsi_col2, fcsi_col3 = st.columns(3)

    with fcsi_col1:
        fcsi_district = st.selectbox(
            "Select District for FCSI",
            sorted(fcsi["ADM2_NAME"].dropna().unique()),
            key="fcsi_district_selector"
        )

    with fcsi_col2:
        fcsi_year = st.selectbox(
            "Select Projection Year",
            sorted(fcsi["Year"].unique()),
            index=0,
            key="fcsi_year_selector"
        )

    with fcsi_col3:
        fcsi_month = st.selectbox(
            "Select Month",
            list(range(1, 13)),
            format_func=lambda x: pd.Timestamp(
                year=2026, month=x, day=1
            ).strftime("%B"),
            key="fcsi_month_selector"
        )

    fcsi_col4, fcsi_col5 = st.columns(2)

    with fcsi_col4:
        fcsi_scenario = st.selectbox(
            "Select Scenario",
            sorted(fcsi["Scenario"].dropna().unique()),
            key="fcsi_scenario_selector"
        )

    with fcsi_col5:
        fcsi_model_options = ["All Models"] + sorted(
            fcsi["Model"].dropna().unique()
        )
        fcsi_model = st.selectbox(
            "Select Climate Model",
            fcsi_model_options,
            key="fcsi_model_selector"
        )

    # Filter selected district and scenario
    fcsi_filtered = fcsi[
        (fcsi["ADM2_NAME"] == fcsi_district) &
        (fcsi["Scenario"] == fcsi_scenario)
    ].copy()

    if fcsi_model != "All Models":
        fcsi_filtered = fcsi_filtered[
            fcsi_filtered["Model"] == fcsi_model
        ]

    # Selected month and year
    selected_fcsi = fcsi_filtered[
        (fcsi_filtered["Year"] == fcsi_year) &
        (fcsi_filtered["Month"] == fcsi_month)
    ].copy()

    if fcsi_model == "All Models":
        selected_score = selected_fcsi["Future_FCSI"].mean()

        if pd.notna(selected_score):
            if selected_score <= low_threshold:
                selected_category = "Low"
            elif selected_score <= high_threshold:
                selected_category = "Medium"
            else:
                selected_category = "High"
        else:
            selected_category = "Unavailable"
    else:
        if len(selected_fcsi) > 0:
            selected_score = selected_fcsi["Future_FCSI"].mean()
            selected_category = selected_fcsi[
                "Future_Stress_Level"
            ].iloc[0]
        else:
            selected_score = float("nan")
            selected_category = "Unavailable"

    # KPI cards
    st.markdown("#### Selected Projection Result")

    kpi1, kpi2, kpi3 = st.columns(3)

    with kpi1:
        st.metric(
            "Future Climate Stress Index",
            f"{selected_score:.3f}"
            if pd.notna(selected_score) else "N/A"
        )

    with kpi2:
        st.metric("Relative Stress Category", selected_category)

    with kpi3:
        st.metric(
            "Models Included",
            str(selected_fcsi["Model"].nunique())
        )

    st.caption(
        f"Relative thresholds: Low ≤ {low_threshold:.3f}; "
        f"Medium ≤ {high_threshold:.3f}; "
        f"High > {high_threshold:.3f}."
    )

    # Annual FCSI trend
    st.markdown("#### District FCSI Trend (2026-2035)")

    if not fcsi_filtered.empty:
        annual_fcsi = (
            fcsi_filtered.groupby("Year")["Future_FCSI"]
            .mean()
            .to_frame()
        )

        st.line_chart(annual_fcsi)

    # Component chart for selected year/month
    st.markdown("#### Stress Component Analysis")

    if not selected_fcsi.empty:
        component_columns = [
            "Rainfall_Stress",
            "Temperature_Stress",
            "Humidity_Stress",
            "Wind_Stress"
        ]

        component_values = (
            selected_fcsi[component_columns].mean()
        )

        component_chart = pd.DataFrame({
            "Mean Stress": component_values
        })

        component_chart.index = [
            "Rainfall",
            "Temperature",
            "Humidity",
            "Wind"
        ]

        st.bar_chart(component_chart)

        # Selected month model comparison
        st.markdown("#### Climate Model Comparison")

        comparison = selected_fcsi[
            ["Model", "Future_FCSI", "Future_Stress_Level"]
        ].sort_values("Future_FCSI", ascending=False)

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("No FCSI records found for this selection.")

    # Full district projection table
    st.markdown("#### District Projection Data")

    display_columns = [
        "ADM2_NAME", "Year", "Month", "Scenario", "Model",
        "Future_FCSI", "Future_Stress_Level",
        "Rainfall_Stress", "Temperature_Stress",
        "Humidity_Stress", "Wind_Stress"
    ]

    st.dataframe(
        fcsi_filtered[display_columns].sort_values(
            ["Year", "Month", "Model"]
        ),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Future FCSI CSV",
        data=fcsi_filtered.to_csv(index=False).encode("utf-8"),
        file_name="Future_Climate_Stress_Index.csv",
        mime="text/csv",
        key="download_future_fcsi"
    )

    st.caption(
        "Methodology: equal-weight composite of four standardized "
        "stress components. Categories use the 33rd and 67th "
        "percentiles of the combined 2026-2035 future dataset. "
        "These are exploratory relative categories and should not "
        "be interpreted as official climate-risk classifications."
    )


    # --------------------------------------------------------
    # BANGLADESH FUTURE CLIMATE DISTRICT MAP
    # --------------------------------------------------------

    st.markdown("---")
    st.subheader("BANGLADESH FUTURE CLIMATE DISTRICT MAP")

    st.write(
        "Explore district-level CMIP6 climate projections "
        "across Bangladesh using an interactive choropleth map."
    )

    map_future = future.copy()
    map_fcsi = pd.read_csv(
        os.path.join(
            BASE,
            "Future_Climate_Stress_Index_2026_2035.csv"
        )
    )

    # Normalize district keys
    map_future["District_Key"] = (
        map_future["ADM2_NAME"].map(normalize_name)
    )

    map_fcsi["District_Key"] = (
        map_fcsi["ADM2_NAME"].map(normalize_name)
    )

    map_future["Year"] = pd.to_numeric(
        map_future["Year"], errors="coerce"
    )
    map_future["Month"] = pd.to_numeric(
        map_future["Month"], errors="coerce"
    )

    map_fcsi["Year"] = pd.to_numeric(
        map_fcsi["Year"], errors="coerce"
    )
    map_fcsi["Month"] = pd.to_numeric(
        map_fcsi["Month"], errors="coerce"
    )

    # Map selectors
    map_col1, map_col2, map_col3 = st.columns(3)

    with map_col1:
        map_year = st.selectbox(
            "Map Projection Year",
            sorted(
                map_future["Year"].dropna().astype(int).unique()
            ),
            index=0,
            key="future_map_year"
        )

    with map_col2:
        map_month_names = {
            1: "January", 2: "February",
            3: "March", 4: "April",
            5: "May", 6: "June",
            7: "July", 8: "August",
            9: "September", 10: "October",
            11: "November", 12: "December"
        }

        map_month = st.selectbox(
            "Map Projection Month",
            list(map_month_names.keys()),
            format_func=lambda x: map_month_names[x],
            index=0,
            key="future_map_month"
        )

    with map_col3:
        map_scenarios = sorted(
            map_future["Scenario"].dropna().astype(str).unique()
        )

        map_scenario = st.selectbox(
            "Map Climate Scenario",
            map_scenarios,
            key="future_map_scenario"
        )

    map_col4, map_col5 = st.columns(2)

    with map_col4:
        map_models = sorted(
            map_future["Model"].dropna().astype(str).unique()
        )

        map_model_options = ["Multi-model Mean"] + map_models

        map_model = st.selectbox(
            "Map Climate Model",
            map_model_options,
            key="future_map_model"
        )

    with map_col5:
        map_variable_options = {
            "Rainfall (mm)": "Rainfall_mm",
            "Temperature (°C)": "Temperature_C",
            "Humidity (%)": "Humidity_Percent",
            "Wind Speed (m/s)": "Wind_Speed_ms",
            "Future Climate Stress Index (FCSI)": "Future_FCSI"
        }

        map_variable_label = st.selectbox(
            "Select Climate Variable",
            list(map_variable_options.keys()),
            key="future_map_variable"
        )

    map_variable = map_variable_options[map_variable_label]

    # --------------------------------------------------------
    # 3. PREPARE SELECTED DISTRICT DATA
    # --------------------------------------------------------

    if map_variable == "Future_FCSI":

        map_source = map_fcsi.copy()

        map_source = map_source[
            (map_source["Year"] == map_year) &
            (map_source["Month"] == map_month) &
            (
                map_source["Scenario"].astype(str).str.upper()
                == str(map_scenario).upper()
            )
        ].copy()

        if map_model != "Multi-model Mean":
            map_source = map_source[
                map_source["Model"] == map_model
            ]

        if not map_source.empty:

            map_source["Future_FCSI"] = pd.to_numeric(
                map_source["Future_FCSI"],
                errors="coerce"
            )

            if map_model == "Multi-model Mean":
                map_values = (
                    map_source.groupby(
                        "District_Key", as_index=False
                    )
                    .agg(
                        Future_FCSI=("Future_FCSI", "mean"),
                        ADM2_NAME=("ADM2_NAME", "first")
                    )
                )
            else:
                map_values = map_source[
                    [
                        "District_Key",
                        "ADM2_NAME",
                        "Future_FCSI"
                    ]
                ].copy()

            map_values = map_values.dropna(
                subset=["Future_FCSI"]
            )

            map_values["Stress_Category"] = np.select(
                [
                    map_values["Future_FCSI"]
                    <= float(map_fcsi["FCSI_Low_Threshold"].iloc[0]),

                    map_values["Future_FCSI"]
                    <= float(map_fcsi["FCSI_High_Threshold"].iloc[0])
                ],
                ["Low", "Medium"],
                default="High"
            )

            map_color_column = "Future_FCSI"

        else:
            map_values = pd.DataFrame()
            map_color_column = "Future_FCSI"

    else:

        map_source = map_future.copy()

        map_source = map_source[
            (map_source["Year"] == map_year) &
            (map_source["Month"] == map_month) &
            (
                map_source["Scenario"].astype(str).str.upper()
                == str(map_scenario).upper()
            )
        ].copy()

        map_source[map_variable] = pd.to_numeric(
            map_source[map_variable],
            errors="coerce"
        )

        if map_model != "Multi-model Mean":
            map_source = map_source[
                map_source["Model"] == map_model
            ]

        if not map_source.empty:

            if map_model == "Multi-model Mean":
                map_values = (
                    map_source.groupby(
                        "District_Key", as_index=False
                    )
                    .agg(
                        **{
                            map_variable: (map_variable, "mean"),
                            "ADM2_NAME": ("ADM2_NAME", "first")
                        }
                    )
                )
            else:
                map_values = map_source[
                    [
                        "District_Key",
                        "ADM2_NAME",
                        map_variable
                    ]
                ].copy()

            map_values = map_values.dropna(
                subset=[map_variable]
            )

        else:
            map_values = pd.DataFrame()

        map_color_column = map_variable

    # --------------------------------------------------------
    # 4. MERGE WITH BANGLADESH DISTRICT GEOMETRY
    # --------------------------------------------------------

    if not map_values.empty:

        map_shape = shape[
            ["District_Key", "GAUL2_NAME", "geometry"]
        ].copy()

        map_gdf = map_shape.merge(
            map_values,
            on="District_Key",
            how="inner"
        )

        map_gdf = gpd.GeoDataFrame(
            map_gdf,
            geometry="geometry",
            crs=shape.crs
        )

        map_gdf = map_gdf.to_crs("EPSG:4326")

        map_gdf["District_Name"] = map_gdf["GAUL2_NAME"]

        st.markdown("### Interactive District Map")

        st.caption(
            f"Year: {map_year} | "
            f"Month: {map_month_names[map_month]} | "
            f"Scenario: {map_scenario} | "
            f"Model: {map_model} | "
            f"Variable: {map_variable_label}"
        )

        # Build GeoJSON
        map_geojson = map_gdf.__geo_interface__

        # Choropleth
        fig_map = px.choropleth(
            map_gdf,
            geojson=map_geojson,
            locations="District_Key",
            featureidkey="properties.District_Key",
            color=map_color_column,
            hover_name="District_Name",
            hover_data={
                map_color_column: ":.3f",
                "District_Key": False
            },
            color_continuous_scale="YlOrRd",
            labels={
                map_color_column: map_variable_label
            },
            title=(
                f"Bangladesh District-wise "
                f"{map_variable_label}"
            )
        )

        fig_map.update_geos(
            fitbounds="locations",
            visible=False
        )

        fig_map.update_layout(
            height=680,
            margin={
                "r": 10,
                "t": 60,
                "l": 10,
                "b": 10
            }
        )

        st.plotly_chart(
            fig_map,
            use_container_width=True,
            key="future_district_choropleth"
        )

        # Summary
        metric1, metric2, metric3 = st.columns(3)

        with metric1:
            st.metric(
                "Districts Displayed",
                len(map_gdf)
            )

        with metric2:
            st.metric(
                "Minimum Value",
                f"{map_gdf[map_color_column].min():.3f}"
            )

        with metric3:
            st.metric(
                "Maximum Value",
                f"{map_gdf[map_color_column].max():.3f}"
            )

        # FCSI category summary
        if map_variable == "Future_FCSI":
            st.markdown("#### Relative Stress Category Summary")

            category_counts = (
                map_gdf["Stress_Category"]
                .value_counts()
                .reindex(
                    ["Low", "Medium", "High"],
                    fill_value=0
                )
            )

            st.dataframe(
                category_counts.rename("District Count"),
                use_container_width=True
            )

        # District table
        st.markdown("#### District-wise Projection Values")

        map_table_columns = [
            "District_Name",
            map_color_column
        ]

        if map_variable == "Future_FCSI":
            map_table_columns.append("Stress_Category")

        map_table = (
            map_gdf[map_table_columns]
            .sort_values("District_Name")
            .rename(
                columns={
                    "District_Name": "District",
                    map_color_column: map_variable_label
                }
            )
        )

        st.dataframe(
            map_table,
            use_container_width=True,
            hide_index=True
        )

        # Download
        st.download_button(
            "Download District Map Data CSV",
            data=map_table.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=(
                f"Bangladesh_{map_variable}_"
                f"{map_year}_{map_month:02d}_"
                f"{map_scenario}.csv"
            ),
            mime="text/csv",
            key="download_future_map_csv"
        )

        st.caption(
            "Data source: CMIP6 scenario-based projections, "
            "2026-2035. Multi-model Mean is the arithmetic "
            "mean of the available climate models. FCSI "
            "categories are future-relative exploratory "
            "categories, not official hazard warnings. "
            "This map does not predict flood occurrence."
        )

        if len(map_gdf) != 64:
            st.warning(
                f"Only {len(map_gdf)} of 64 districts "
                "were matched for this selection."
            )

    else:
        st.warning(
            "No district projection records were found "
            "for the selected parameters."
        )

    # --------------------------------------------------------
    # END OF BANGLADESH FUTURE CLIMATE DISTRICT MAP
    # --------------------------------------------------------

# MODEL PERFORMANCE
# ------------------------------------------------------------

elif page == "Model Performance":

    st.subheader("Machine Learning Model Performance")

    st.write(
        "Previously evaluated results on the 2023–2025 test period."
    )

    st.dataframe(comparison, use_container_width=True, hide_index=True)

    metric = st.selectbox("Choose Performance Metric", ["MAE", "RMSE", "R2"])

    fig = px.bar(
        comparison,
        x="Model",
        y=metric,
        color="Model",
        title=f"Model Comparison: {metric}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Log District XGBoost achieved MAE 71.1967 mm, RMSE "
        "122.1639 mm and R² 0.6748 on the historical test set. "
        "These results belong to the previously evaluated model, "
        "not the newly trained dashboard deployment model."
    )

# ------------------------------------------------------------
# DISTRICT CLIMATE MAP
# ------------------------------------------------------------

elif page == "District Climate Map":

    st.subheader("Bangladesh District-wise Climate Map")

    map_type = st.selectbox(
        "Select Map Data",
        [
            "Next-Month Rainfall Estimate",
            "Future Average Rainfall",
            "Future Average Temperature"
        ]
    )

    if map_type == "Next-Month Rainfall Estimate":

        map_data = predictions[
            ["District_Key", "Predicted_Rainfall_mm"]
        ].copy()

        map_data = map_data.rename(
            columns={
                "Predicted_Rainfall_mm": "Map_Value"
            }
        )

        color_title = "Estimated Rainfall (mm)"
        map_title = "District-wise Next-Month Rainfall Estimate"

    else:

        scenario = st.selectbox(
            "Select Future Scenario",
            sorted(future["Scenario"].unique())
        )

        future_data = future[
            future["Scenario"] == scenario
        ]

        if map_type == "Future Average Rainfall":
            variable = "Rainfall_mm"
            color_title = "Average Monthly Rainfall (mm)"
        else:
            variable = "Temperature_C"
            color_title = "Average Temperature (°C)"

        map_data = (
            future_data.groupby("District_Key")[variable]
            .mean()
            .reset_index()
            .rename(columns={variable: "Map_Value"})
        )

        map_title = f"{map_type}: {scenario.upper()}"

    merged = shape.merge(
        map_data,
        on="District_Key",
        how="left"
    )

    matched = merged["Map_Value"].notna().sum()

    st.metric("Districts Matched", f"{matched}/64")

    if matched != 64:
        st.warning(
            "Some district names did not match. The map shows "
            "only districts with matched data."
        )

    geojson = merged.__geo_interface__

    fig = px.choropleth_mapbox(
        merged,
        geojson=geojson,
        locations="District_Key",
        featureidkey="properties.District_Key",
        color="Map_Value",
        hover_name="GAUL2_NAME",
        color_continuous_scale="YlOrRd",
        mapbox_style="carto-positron",
        center={"lat": 23.7, "lon": 90.35},
        zoom=5.2,
        opacity=0.75,
        title=map_title,
        labels={"Map_Value": color_title}
    )

    fig.update_layout(
        margin={"r": 0, "t": 45, "l": 0, "b": 0},
        height=650
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Map values represent model estimates or climate-model "
        "projections, depending on the selected layer. They are "
        "not official disaster-risk classifications."
    )


# ------------------------------------------------------------
# HISTORICAL CLIMATE STRESS MONITORING
# ------------------------------------------------------------

elif page == "Climate Stress Monitoring":

    st.subheader("Historical Climate Stress Monitoring (2015–2025)")

    st.write(
        "Explore district-level historical climate stress using "
        "the Climate Stress Index (CSI)."
    )

    @st.cache_data
    def load_csi_data():
        data = pd.read_csv(CSI_PATH)
        data["District_Key"] = data["District"].map(normalize_name)
        data["Year"] = pd.to_numeric(data["Year"])
        data["Month"] = pd.to_numeric(data["Month"])
        return data

    csi_data = load_csi_data()

    # --------------------------------------------------------
    # FILTERS
    # --------------------------------------------------------

    st.markdown("### Select District and Period")

    f1, f2, f3 = st.columns(3)

    district_options = sorted(csi_data["District"].unique())

    with f1:
        selected_district = st.selectbox(
            "Select District",
            district_options,
            key="csi_district"
        )

    with f2:
        selected_year = st.selectbox(
            "Select Year",
            sorted(csi_data["Year"].unique()),
            index=len(sorted(csi_data["Year"].unique())) - 1,
            key="csi_year"
        )

    month_names = {
        1: "January", 2: "February", 3: "March",
        4: "April", 5: "May", 6: "June",
        7: "July", 8: "August", 9: "September",
        10: "October", 11: "November", 12: "December"
    }

    with f3:
        selected_month_name = st.selectbox(
            "Select Month",
            list(month_names.values()),
            index=5,
            key="csi_month"
        )

    selected_month = [
        month for month, name in month_names.items()
        if name == selected_month_name
    ][0]

    # --------------------------------------------------------
    # SELECTED DISTRICT RECORD
    # --------------------------------------------------------

    selected_record = csi_data[
        (csi_data["District"] == selected_district)
        & (csi_data["Year"] == selected_year)
        & (csi_data["Month"] == selected_month)
    ]

    if selected_record.empty:
        st.warning("No CSI record available for this selection.")
        st.stop()

    record = selected_record.iloc[0]

    csi_value = float(record["Monthly_CSI"])
    stress_level = record["Climate_Stress_Level"]

    # --------------------------------------------------------
    # CSI SUMMARY
    # --------------------------------------------------------

    st.markdown("### Climate Stress Summary")

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Monthly CSI",
        f"{csi_value:.4f}"
    )

    m2.metric(
        "Relative Stress Category",
        stress_level
    )

    m3.metric(
        "Rainfall",
        f'{record["Rainfall_mm"]:.2f} mm'
    )

    if stress_level == "High":
        st.warning("Relative historical stress category: HIGH")
    elif stress_level == "Medium":
        st.info("Relative historical stress category: MEDIUM")
    else:
        st.success("Relative historical stress category: LOW")

    st.caption(
        "Categories use the historical 33rd and 67th percentile "
        "thresholds: -0.304015 and 0.345327."
    )

    # --------------------------------------------------------
    # HISTORICAL CSI TREND
    # --------------------------------------------------------

    st.markdown("### District Historical CSI Trend")

    district_history = csi_data[
        csi_data["District"] == selected_district
    ].copy()

    district_history["Date"] = pd.to_datetime(
        district_history["Date"], errors="coerce"
    )

    district_history = district_history.sort_values("Date")

    trend_fig = px.line(
        district_history,
        x="Date",
        y="Monthly_CSI",
        markers=True,
        title=f"Monthly CSI Trend: {selected_district}",
        hover_data=["Climate_Stress_Level"]
    )

    trend_fig.add_hline(
        y=-0.304015,
        line_dash="dash",
        annotation_text="Low / Medium threshold"
    )

    trend_fig.add_hline(
        y=0.345327,
        line_dash="dash",
        annotation_text="Medium / High threshold"
    )

    trend_fig.update_layout(
        xaxis_title="Year",
        yaxis_title="Monthly CSI",
        height=430
    )

    st.plotly_chart(trend_fig, use_container_width=True)

    # --------------------------------------------------------
    # FOUR COMPONENTS
    # --------------------------------------------------------

    st.markdown("### Climate Stress Components")

    component_labels = {
        "Rainfall_Stress": "Rainfall Stress",
        "Temperature_Stress": "Temperature Stress",
        "Soil_Moisture_Stress": "Soil Moisture Stress",
        "NDVI_Stress": "NDVI Stress"
    }

    component_data = pd.DataFrame({
        "Component": list(component_labels.values()),
        "Stress Score": [
            float(record[column])
            for column in component_labels.keys()
        ]
    })

    component_fig = px.bar(
        component_data,
        x="Component",
        y="Stress Score",
        title="Four CSI Component Scores",
        hover_data=["Stress Score"]
    )

    component_fig.add_hline(y=0, line_dash="dash")

    component_fig.update_layout(height=400)

    st.plotly_chart(
        component_fig,
        use_container_width=True
    )

    st.caption(
        "Positive and negative component scores indicate the direction "
        "of standardized stress relative to the historical baseline."
    )

    # --------------------------------------------------------
    # BANGLADESH DISTRICT CSI MAP
    # --------------------------------------------------------

    st.markdown("### Bangladesh District-wise Climate Stress Map")

    map_data = csi_data[
        (csi_data["Year"] == selected_year)
        & (csi_data["Month"] == selected_month)
    ][
        ["District_Key", "Monthly_CSI", "Climate_Stress_Level"]
    ].copy()

    map_data = map_data.rename(
        columns={"Monthly_CSI": "Map_CSI"}
    )

    merged = shape.merge(
        map_data,
        on="District_Key",
        how="left"
    )

    matched = merged["Map_CSI"].notna().sum()

    st.metric(
        "Districts Matched on Map",
        f"{matched}/64"
    )

    if matched != 64:
        st.warning(
            "Some district names did not match. "
            "Please inspect the district boundary data."
        )

    if matched > 0:

        geojson = merged.__geo_interface__

        map_fig = px.choropleth_mapbox(
            merged,
            geojson=geojson,
            locations="District_Key",
            featureidkey="properties.District_Key",
            color="Map_CSI",
            hover_name="GAUL2_NAME",
            hover_data={
                "Map_CSI": ":.4f",
                "Climate_Stress_Level": True,
                "District_Key": False
            },
            color_continuous_scale="RdYlGn_r",
            mapbox_style="carto-positron",
            center={"lat": 23.7, "lon": 90.35},
            zoom=5.2,
            opacity=0.75,
            title=(
                f"District CSI: {selected_month_name} "
                f"{selected_year}"
            ),
            labels={"Map_CSI": "Monthly CSI"}
        )

        map_fig.update_layout(
            margin={"r": 0, "t": 45, "l": 0, "b": 0},
            height=650
        )

        st.plotly_chart(
            map_fig,
            use_container_width=True
        )

    # --------------------------------------------------------
    # DATA TABLE AND DOWNLOAD
    # --------------------------------------------------------

    st.markdown("### Selected District CSI Records")

    display_columns = [
        "District",
        "Year",
        "Month",
        "Rainfall_mm",
        "Temperature_C",
        "Soil_Moisture",
        "NDVI",
        "Monthly_CSI",
        "Climate_Stress_Level"
    ]

    display_data = district_history[display_columns].copy()

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download District CSI Data",
        display_data.to_csv(index=False),
        file_name=f"{selected_district}_CSI_2015_2025.csv",
        mime="text/csv"
    )

    st.caption(
        "Research note: CSI is a designed composite index based on "
        "historical standardized anomalies. Low, Medium and High are "
        "relative historical stress categories, not official hazard "
        "warnings or verified disaster-event predictions."
    )


# ------------------------------------------------------------
# ACTUAL VS PREDICTED
# ------------------------------------------------------------

elif page == "Actual vs Predicted":

    st.subheader("Actual vs Predicted Rainfall Analysis")

    available_models = [
        name for name, path in PREDICTION_FILES.items()
        if os.path.isfile(path)
    ]

    selected_model = st.selectbox(
        "Select Evaluated Model", available_models
    )

    df = pd.read_csv(PREDICTION_FILES[selected_model])

    if "Actual_Rainfall" in df.columns:
        actual_col = "Actual_Rainfall"
        predicted_col = "Predicted_Rainfall"
    else:
        actual_col = "Actual_Rainfall_mm"
        predicted_col = "Predicted_Rainfall_mm"

    districts = ["All Districts"] + sorted(df["District"].unique())

    district = st.selectbox("Select District", districts)

    if district != "All Districts":
        df = df[df["District"] == district].copy()

    c1, c2, c3 = st.columns(3)

    mae = np.mean(
        np.abs(df[actual_col] - df[predicted_col])
    )

    rmse = np.sqrt(
        np.mean((df[actual_col] - df[predicted_col]) ** 2)
    )

    c1.metric("Records", len(df))
    c2.metric("MAE (mm)", f"{mae:.2f}")
    c3.metric("RMSE (mm)", f"{rmse:.2f}")

    fig = px.scatter(
        df,
        x=actual_col,
        y=predicted_col,
        opacity=0.55,
        hover_data=["District", "Target_Year", "Target_Month"],
        title=f"{selected_model}: Actual vs Predicted Rainfall"
    )

    maximum = max(
        df[actual_col].max(),
        df[predicted_col].max()
    )

    fig.add_trace(
        go.Scatter(
            x=[0, maximum],
            y=[0, maximum],
            mode="lines",
            name="Perfect Prediction Reference"
        )
    )

    fig.update_layout(
        xaxis_title="Actual Rainfall (mm)",
        yaxis_title="Predicted Rainfall (mm)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Prediction Records")

    display = df[
        ["District", "Target_Year", "Target_Month",
         actual_col, predicted_col]
    ].copy()

    st.dataframe(display, use_container_width=True, hide_index=True)

    st.download_button(
        "Download Actual vs Predicted CSV",
        display.to_csv(index=False),
        "actual_vs_predicted_rainfall.csv",
        "text/csv"
    )

    st.caption(
        "The diagonal line represents perfect agreement. "
        "Points farther from this line indicate larger prediction errors."
    )

# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.markdown("---")

st.caption(
    "Research Prototype | Bangladesh Climate Analytics | "
    "Historical Data: 2015–2025 | CMIP6 Projection: 2026–2035"
)
