"""Advanced Data Science: interactive ASE sensor and reference NO₂ dashboard.

Expected repository structure:
    app.py
    requirements.txt
    data/ASE4.csv ... data/ASE13.csv
    data/model_results.csv
    data/gradient_boosting_pipeline.joblib
    data/shap_results.csv
"""

# Path provides a platform-independent way to build paths to local files.
from pathlib import Path

# Pandas handles the tabular CSV data and the summary calculations.
import joblib
import numpy as np
import pandas as pd
# Plotly Express creates the interactive line and bar charts.
import plotly.express as px
import plotly.graph_objects as go
# Streamlit supplies the dashboard controls, tables, tabs and messages.
import streamlit as st

# ============================================================
# SECTION 6.6 - PAGE SETTINGS AND NAVIGATION
# ============================================================
# Set the browser title, icon and wide layout before drawing page elements.
st.set_page_config(page_title="NO₂ Prediction Dashboard", page_icon="🌍", layout="wide")
# Red sidebar with readable text and light input controls.
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] { background-color: #a51d2d; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] [role="radiogroup"] label { color: white; }
    [data-testid="stSidebar"] [data-testid="stAlert"] p,
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] p { color: #222; }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background: #fff; color: #222; }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small { color: #444; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Air Quality NO₂ Prediction Dashboard")
st.caption("Advanced Data Science Project | ASE Sensor Analysis and Machine Learning")

# Build the data directory relative to this script, not the working directory.
DATA_FOLDER = Path(__file__).resolve().parent / "data"
# Map each displayed sensor name to its CSV filename in the data folder.
SENSOR_FILES = {
    "ASE4": "ASE4.csv", "ASE5": "ASE5.csv", "ASE6": "ASE6.csv",
    "ASE7": "ASE7.csv", "ASE8": "ASE8.csv", "ASE10": "ASE10.csv",
    "ASE11": "ASE11.csv", "ASE12": "ASE12.csv", "ASE13": "ASE13.csv",
}
# Map the station choices to the corresponding CSV column names.
REFERENCE_COLUMNS = {"SUD3": "SUD3_NO2", "QDP": "QDP_NO2"}


# Cache CSV reading so changing a filter does not repeatedly reload the same files.
@st.cache_data(show_spinner=False)
# Add the selected sensor label so rows remain identifiable after combining files.
def load_sensor_file(file_path: str, sensor_name: str) -> pd.DataFrame:
    # The original datasets use semicolon delimiters and 'NA' for missing values.
    frame = pd.read_csv(file_path, sep=";", na_values=["NA"])
    frame["Sensor"] = sensor_name
    return frame


@st.cache_data(show_spinner=False)
# Read the saved Colab evaluation table only when needed.
def load_model_results(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)


# ============================================================
# SECTION 6.1 - SIDEBAR SENSOR SELECTION AND DATA LOADING
# ============================================================
st.sidebar.title("NO₂ Prediction Project")
page = st.sidebar.radio("Go to section", [
    "1. Home", "2. Dataset", "3. Pre-processing", "4. Exploration (EDA)",
    "5. Modelling", "6. Predict NO₂", "7. SHAP & Findings"
])
# Add the upload controls without modifying existing dashboard filters.
st.sidebar.divider()
st.sidebar.header("Data source")
st.sidebar.markdown('<p style="color: #ffffff !important; font-size: 0.875rem;">Upload compatible ASE measurements to estimate reference NO₂.</p>', unsafe_allow_html=True)
uploaded_file = st.sidebar.file_uploader(
    "Upload a CSV with the same columns (optional)", type=["csv"], key="prediction_csv"
)

if uploaded_file is not None:
    st.sidebar.success("Using your uploaded file for predictions")
else:
    st.sidebar.info("Using repository datasets for exploration")

st.sidebar.divider()
st.sidebar.header("Dashboard Filters")
st.sidebar.write("Choose the ASE sensors, reference station and recording period.")
# Allow multiple sensors to be selected simultaneously in the sidebar.
selected_sensors = st.sidebar.multiselect(
    "ASE sensors", options=list(SENSOR_FILES), default=["ASE4", "ASE5"]
)
# Choose which reference station columns appear in tables and charts.
selected_station = st.sidebar.selectbox("Reference station measurements to display", ["Both", "SUD3", "QDP"])

if page in ["2. Dataset", "3. Pre-processing", "4. Exploration (EDA)"]:
    # Stop early when no sensor has been selected, avoiding empty-data errors.
    if not selected_sensors:
        st.info("Select at least one ASE sensor in the sidebar to view the dashboard.")
        st.stop()

    # Store each successfully loaded sensor table before combining them.
    loaded_frames = []
    # Load each selected sensor independently and check that its file exists.
    for sensor in selected_sensors:
        path = DATA_FOLDER / SENSOR_FILES[sensor]
        # Show a helpful error if a requested dataset has not been uploaded.
        if not path.is_file():
            st.error(f"Missing dataset: data/{path.name}. Upload this CSV to the repository's data folder.")
            st.stop()
        try:
            # Use the cached CSV reader and attach the current sensor name.
            loaded_frames.append(load_sensor_file(str(path), sensor))
        # Handle file and CSV parsing errors with a readable dashboard message.
        except (OSError, ValueError, pd.errors.ParserError) as error:
            st.error(f"Unable to read {path.name}: {error}")
            st.stop()

    # Keep the raw combined dataset separate from derived columns used for charts.
    # Stack selected datasets row-wise into one table for analysis.
    combined_df = pd.concat(loaded_frames, ignore_index=True)
    # These columns are needed by the date filter and NO₂ visualisations.
    required_columns = {"date", "ASE_NO2", "SUD3_NO2", "QDP_NO2"}
    # Detect absent columns before trying to access them later.
    missing_columns = required_columns - set(combined_df.columns)
    if missing_columns:
        st.error("Required columns are missing: " + ", ".join(sorted(missing_columns)))
        st.stop()

    # The station selector chooses which reference measurements to display.
    # It does NOT filter observations by site: the raw CSV location mapping
    # would need to be verified before doing that.
    # Select one or both reference measurement columns without dropping any rows.
    reference_cols = (
        list(REFERENCE_COLUMNS.values()) if selected_station == "Both"
        else [REFERENCE_COLUMNS[selected_station]]
    )

    # ============================================================
    # SECTION 6.5 - DATE RANGE FILTER
    # ============================================================
    # Convert dates once and keep the original data for quality analysis.
    # Create a working copy so conversions do not change the raw quality statistics.
    chart_df = combined_df.copy()
    # Convert date text to timestamps; invalid entries become missing timestamps.
    chart_df["date"] = pd.to_datetime(chart_df["date"], errors="coerce")
    # Convert plotted values to numbers; nonnumeric entries become missing values.
    for col in ["ASE_NO2", *REFERENCE_COLUMNS.values()]:
        chart_df[col] = pd.to_numeric(chart_df[col], errors="coerce")

    # Find the available recording period using only valid timestamps.
    valid_dates = chart_df["date"].dropna()
    # Avoid showing a date picker with invalid minimum or maximum dates.
    if valid_dates.empty:
        st.sidebar.warning("No valid dates found; time-series charts are unavailable.")
        filtered_df = chart_df.iloc[0:0].copy()
    else:
        # Determine the earliest and latest dates across the selected sensor files.
        earliest, latest = valid_dates.min().date(), valid_dates.max().date()
        # Let users narrow the displayed graph period using the sidebar.
        chosen_dates = st.sidebar.date_input(
            "Recording period", value=(earliest, latest),
            min_value=earliest, max_value=latest
        )
        # A complete date range contains two values; a partial choice may contain one.
        if isinstance(chosen_dates, (tuple, list)) and len(chosen_dates) == 2:
            start_date, end_date = chosen_dates
            # Only apply the filter when the date range is in chronological order.
            if start_date <= end_date:
                # Keep rows whose dates fall within the selected inclusive range.
                filtered_df = chart_df.loc[
                    chart_df["date"].dt.date.between(start_date, end_date)
                ].copy()
            else:
                st.sidebar.warning("Start date must be before the end date.")
                filtered_df = chart_df.iloc[0:0].copy()
        else:
            st.sidebar.info("Select both a start and end date.")
            filtered_df = chart_df.iloc[0:0].copy()


# ============================================================
# SECTION 6.2 - OVERVIEW AND REFERENCE MEASUREMENTS
# ============================================================
# Display high-level totals and the original measurements for selected sensors.
if page == "2. Dataset":
    st.header("Project Overview")
    st.write(
        "Explore raw ASE sensor signals and NO₂ reference measurements "
        "from the SUD3 and QDP monitoring stations. Compare the regression "
        "models developed in Google Colab."
    )
    # Place three headline metrics side by side.
    a, b, c = st.columns(3)
    a.metric("Selected sensors", len(selected_sensors))
    b.metric("Total observations", f"{len(combined_df):,}")
    c.metric("Observations in date range", f"{len(filtered_df):,}")

    st.subheader("Selected Sensor Data")
    st.dataframe(combined_df, use_container_width=True)

    st.subheader("Reference NO₂ Measurements")
    st.caption("The station choice selects reference columns; it does not filter sensor rows by location.")
    st.dataframe(
        combined_df[["Sensor", "date", *reference_cols]],
        use_container_width=True, hide_index=True
    )

# ============================================================
# SECTION 6.3 - INTERACTIVE TIME-SERIES GRAPHS
# ============================================================
# Show time-series plots only for the chosen date range.
if page == "4. Exploration (EDA)":
    st.header("Interactive Sensor and Reference Graphs")
    # Explain what should be checked before the dashboard is submitted.
    st.caption(
        "ASE_NO2 may represent an uncalibrated sensor signal rather than NO₂ "
        "concentration. Compare its shape with reference measurements, not "
        "its numerical magnitude, unless units and calibration are confirmed."
    )
    st.write(f"Observations in selected date range: **{len(filtered_df):,}**")
    # Give users the option to hide or show the reference-station chart.
    show_reference = st.checkbox("Show reference station measurements", value=True)

    # Avoid plotting when no valid dated rows match the current selection.
    if filtered_df.empty:
        st.warning("No valid dated measurements are available for this selection.")
    else:
        # Separate charts avoid implying that raw ASE and reference values
        # necessarily share the same units or measurement scale.
        # Exclude missing ASE readings so the plotted line uses valid values.
        ase_graph = filtered_df.dropna(subset=["ASE_NO2"])
        if not ase_graph.empty:
            # Plot each selected ASE sensor as a separate line.
            fig_ase = px.line(
                ase_graph.sort_values("date"), x="date", y="ASE_NO2",
                color="Sensor", title="ASE NO₂ Sensor Signal Over Time",
                labels={"date": "Date and Time", "ASE_NO2": "ASE_NO2 (raw value; units unverified)"}
            )
            st.plotly_chart(fig_ase, use_container_width=True)
        else:
            st.info("No ASE_NO2 readings are available in the selected period.")

        # Build reference-station lines only when the checkbox is enabled.
        if show_reference:
            # Reference readings may be repeated in each sensor file.
            # Remove exact date/value duplicates for each station, without
            # assuming all sensors have the same timestamps.
            # Collect the selected station series before combining them for plotting.
            ref_parts = []
            # Prepare a separate reference series for each selected monitoring station.
            for col in reference_cols:
                # Remove missing and exact duplicate timestamp/value pairs from the reference series.
                ref = filtered_df[["date", col]].dropna().drop_duplicates().copy()
                ref = ref.rename(columns={col: "Reference_NO2"})
                # Add a readable legend label for each reference station.
                ref["Station"] = col.replace("_NO2", "")
                ref_parts.append(ref)
            if ref_parts:
                # Join the prepared station series into one long-form plotting table.
                reference_plot = pd.concat(ref_parts, ignore_index=True)
                if not reference_plot.empty:
                    # Plot the reference measurements separately from raw ASE sensor signals.
                    fig_ref = px.line(
                        reference_plot.sort_values("date"), x="date", y="Reference_NO2",
                        color="Station", title="Reference Station NO₂ Measurements",
                        labels={"date": "Date and Time", "Reference_NO2": "Reference NO₂ (dataset units)"}
                    )
                    st.plotly_chart(fig_ref, use_container_width=True)
                else:
                    st.info("No reference NO₂ measurements are available in this period.")

# ============================================================
# SECTION 6.4 - MACHINE LEARNING MODEL COMPARISON
# ============================================================
# Show saved model evaluation results rather than training models in Streamlit.
if page == "5. Modelling":
    st.header("Machine Learning Model Comparison")
    st.write("Results exported from the four regression models in Colab Section 5.3.")
    # Locate the CSV exported from the Colab model evaluation section.
    results_path = DATA_FOLDER / "model_results.csv"
    # Show an upload reminder when the results CSV is unavailable.
    if not results_path.is_file():
        st.warning("Upload model_results.csv to the repository's data folder.")
    else:
        try:
            # Load the results table from the repository data directory.
            results_df = load_model_results(str(results_path))
            # Require the model name and three evaluation metrics for comparison.
            expected = {"Model", "MAE", "RMSE", "R2"}
            # Identify missing fields before constructing charts or finding the best model.
            absent = expected - set(results_df.columns)
            if absent:
                st.error("Model results file is missing columns: " + ", ".join(sorted(absent)))
            else:
                # Ensure the evaluation metrics can be compared numerically.
                for metric in ("MAE", "RMSE", "R2"):
                    results_df[metric] = pd.to_numeric(results_df[metric], errors="coerce")
                st.subheader("Model Evaluation Results")
                st.dataframe(results_df, use_container_width=True, hide_index=True)
                # Populate the model selector using names actually present in the CSV.
                model_options = results_df["Model"].dropna().astype(str).tolist()
                # Allow users to compare any subset of the available models.
                chosen_models = st.multiselect(
                    "Regression models to compare", model_options, default=model_options
                )
                # Switch the comparison chart between MAE, RMSE and R².
                metric = st.selectbox("Evaluation metric", ["MAE", "RMSE", "R2"])
                # Restrict the plot to chosen models with a valid value for this metric.
                selected_results = results_df[results_df["Model"].isin(chosen_models)].dropna(subset=[metric])
                if not selected_results.empty:
                    # Draw a bar for each selected regression model.
                    fig_models = px.bar(
                        selected_results, x="Model", y=metric, color="Model",
                        title=f"Regression Model Performance: {metric}"
                    )
                    st.plotly_chart(fig_models, use_container_width=True)
                else:
                    st.info("Select models with valid results to display a comparison.")
                # Identify the best model among the selected models and metric.
                if not selected_results.empty:
                    best_index = (
                        selected_results[metric].idxmax()
                        if metric == "R2"
                        else selected_results[metric].idxmin()
                    )
                    best = selected_results.loc[best_index]
                    metric_label = "R²" if metric == "R2" else metric
                    unit = "" if metric == "R2" else " µg/m³"
                    st.success(
                        f"Best model for {metric_label}: "
                        f"{best['Model']} ({best[metric]:.3f}{unit})"
                    )
                st.caption("Lower MAE and RMSE are better; higher R² is generally better.")
        # Handle file and CSV parsing errors with a readable dashboard message.
        except (OSError, ValueError, pd.errors.ParserError) as error:
            st.error(f"Unable to load model results: {error}")

# ============================================================
# SECTION 6.7 - DATA QUALITY AND DESCRIPTIVE STATISTICS
# ============================================================
# Analyse the original loaded rows, independently of the graph date filter.
if page == "3. Pre-processing":
    st.header("Data Quality and Statistics")
    st.write("These statistics use the original selected CSV rows, before date filtering.")
    # Use only source columns and the sensor identifier. No artificial
    # Reference_NO2 column is added, so it cannot inflate missing counts.
    # Count empty cells separately for each original dataset column.
    missing_counts = combined_df.isna().sum()
    # Express missing cells as a percentage of the total selected rows.
    missing_pct = combined_df.isna().mean().mul(100)
    total_missing = int(missing_counts.sum())
    # Place three headline metrics side by side.
    a, b, c = st.columns(3)
    a.metric("Total observations", f"{len(combined_df):,}")
    b.metric("Selected sensors", len(selected_sensors))
    c.metric("Missing cells", f"{total_missing:,}")

    st.subheader("Missing Value Analysis")
    # Build a readable table with counts and percentages for each column.
    missing_table = pd.DataFrame({
        "Column": combined_df.columns,
        "Missing Values": missing_counts.to_numpy(),
        "Missing (%)": missing_pct.to_numpy()
    })
    st.dataframe(missing_table, use_container_width=True, hide_index=True)
    # Visualise which columns contain the greatest share of missing values.
    fig_missing = px.bar(
        missing_table, x="Column", y="Missing (%)",
        title="Percentage of Missing Values by Column"
    )
    st.plotly_chart(fig_missing, use_container_width=True)

    st.subheader("Descriptive Statistics")
    # Some numeric columns can be read as text if they contain mixed entries.
    # Describe columns that Pandas has identified as numeric in the raw CSVs.
    # Keep numeric columns for mean, standard deviation and other statistics.
    numeric_data = combined_df.select_dtypes(include="number")
    # Handle datasets where no numeric columns are recognised.
    if numeric_data.empty:
        st.info("No numeric columns were detected for descriptive statistics.")
    else:
        st.dataframe(numeric_data.describe(), use_container_width=True)

    st.subheader("Missing Values by Sensor")
    # Count missing cells per sensor without relying on newer Pandas options.
    # Count missing entries across all columns for each individual row.
    sensor_missing = combined_df.isna().sum(axis=1)
    # Group row-level missing counts by sensor for a per-sensor summary.
    by_sensor = pd.DataFrame({
        "Sensor": combined_df["Sensor"],
        "Missing Cells": sensor_missing
    }).groupby("Sensor", as_index=False).agg(
        Observations=("Missing Cells", "size"),
        **{"Missing Cells": ("Missing Cells", "sum")}
    )
    st.dataframe(by_sensor, use_container_width=True, hide_index=True)

# ============================================================
# SECTION 6.9 - CSV UPLOAD AND NO2 PREDICTION PIPELINE
# ============================================================

# Use the same seven features and order as Colab Section 4.1.
prediction_features = [
    "ASE_NO2", "ASE_NO", "ASE_CO", "ASE_Ox", "ASE_T", "ASE_HR", "ASE_PA"
]
pipeline_path = DATA_FOLDER / "gradient_boosting_pipeline.joblib"

# Load only the trusted pipeline exported from our own notebook.
@st.cache_resource
def load_prediction_pipeline(path, modified_time):
    return joblib.load(path)

if page == "6. Predict NO₂" and uploaded_file is not None:
    st.divider()
    st.header("Uploaded Dataset and NO₂ Predictions")
    st.caption("Separate from the original sensor filters and saved evaluation results.")
    try:
        # Accept comma- or semicolon-separated files.
        uploaded_df = pd.read_csv(uploaded_file, sep=None, engine="python", na_values=["NA"])
        uploaded_df.columns = uploaded_df.columns.str.strip()
        missing_features = [f for f in prediction_features if f not in uploaded_df.columns]

        a, b = st.columns(2)
        a.metric("Uploaded observations", len(uploaded_df))
        b.metric("Dataset columns", len(uploaded_df.columns))
        st.subheader("Uploaded Dataset Preview")
        st.dataframe(uploaded_df.head(), use_container_width=True)

        if uploaded_df.empty:
            st.error("The uploaded dataset contains no observations.")
        elif uploaded_df.columns.duplicated().any():
            st.error("Duplicate column names detected. Please correct the CSV.")
        elif missing_features:
            st.error("Required columns are missing: " + ", ".join(missing_features))
        else:
            # Convert invalid numerical entries to missing values.
            X_uploaded = uploaded_df[prediction_features].apply(pd.to_numeric, errors="coerce")
            X_uploaded = X_uploaded.replace([np.inf, -np.inf], np.nan)
            st.subheader("Uploaded Dataset Quality")
            st.dataframe(pd.DataFrame({
                "Feature": prediction_features,
                "Missing Values": X_uploaded.isna().sum().to_numpy()
            }), hide_index=True)

            if X_uploaded.isna().all(axis=1).any():
                st.error("Some rows contain no valid predictor measurements. Correct these rows before prediction.")
            elif not pipeline_path.is_file():
                st.error("Upload gradient_boosting_pipeline.joblib to the repository's data folder.")
            else:
                st.caption("Input units and sensor measurement scales must match the training dataset.")
                # A checkbox preserves the results during download-triggered reruns.
                if st.checkbox("Generate NO₂ Predictions", key="generate_uploaded_predictions"):
                    pipeline = load_prediction_pipeline(str(pipeline_path), pipeline_path.stat().st_mtime_ns)
                    # The fitted pipeline applies training medians automatically.
                    predictions = pipeline.predict(X_uploaded)
                    prediction_df = uploaded_df.copy()
                    prediction_df["Predicted_NO2"] = predictions
                    st.success("Predictions generated successfully.")
                    a, b, c = st.columns(3)
                    a.metric("Mean predicted NO₂", f"{predictions.mean():.2f} µg/m³")
                    b.metric("Minimum predicted NO₂", f"{predictions.min():.2f} µg/m³")
                    c.metric("Maximum predicted NO₂", f"{predictions.max():.2f} µg/m³")
                    st.subheader("Prediction Results")
                    st.dataframe(prediction_df, use_container_width=True)
                    graph_df = pd.DataFrame({
                        "Observation": range(1, len(predictions) + 1),
                        "Predicted_NO2": predictions
                    })
                    fig_predictions = px.line(graph_df, x="Observation", y="Predicted_NO2",
                        title="Predicted NO₂ Concentrations",
                        labels={"Predicted_NO2": "Predicted NO₂ (µg/m³)"})
                    st.plotly_chart(fig_predictions, use_container_width=True)
                    st.download_button("Download Prediction Results",
                        data=prediction_df.to_csv(index=False).encode("utf-8"),
                        file_name="NO2_predictions.csv", mime="text/csv")
                    st.caption("These are model estimates, not reference measurements or future forecasts.")
    except Exception as error:
        st.error(f"Unable to process the uploaded dataset: {error}")


if page == "1. Home":
    st.header("1. Project Overview")
    st.write(
        "This project investigates the effectiveness of machine learning "
        "regression models in predicting reference NO₂ concentrations using "
        "low-cost ASE sensor measurements from Rouen, France."
    )
    st.caption("Summary of the original Colab experiment.")
    a, b, c = st.columns(3)
    a.metric("ASE Sensors", "9")
    b.metric("Original Observations", "30,219")
    c.metric("Cleaned Observations", "28,739")

    st.subheader("Best Performing Model")
    st.success("Gradient Boosting Regression")
    a, b, c = st.columns(3)
    a.metric("MAE", "8.860 µg/m³")
    b.metric("RMSE", "12.887 µg/m³")
    c.metric("R²", "0.709")
    st.write(
        "Use the sidebar to explore the datasets, preprocessing, model "
        "performance, predictions and SHAP explanations."
    )


if page == "6. Predict NO₂" and uploaded_file is None:
    st.header("6. Predict NO₂")
    st.info("Upload a compatible CSV using the sidebar to generate predictions.")
    st.write("Required predictors:", prediction_features)

# ============================================================
# SECTION 6.10 - SHAP RESULTS FROM COLAB CSV
# ============================================================
if page == "7. SHAP & Findings":

    st.header("7. SHAP Analysis and Findings")
    st.caption("Saved SHAP explanations from the original Colab analysis, not the uploaded dataset.")
    shap_path = DATA_FOLDER / "shap_results.csv"
    if not shap_path.is_file():
        st.warning("Upload shap_results.csv to the data folder.")
    else:
        try:
            results = pd.read_csv(shap_path)
            required = {"Observation", "Feature", "Feature_Value", "SHAP_Value", "Base_Value"}
            if not required.issubset(results.columns) or results.empty:
                raise ValueError("SHAP CSV is empty or missing required columns.")
            for col in ["Feature_Value", "SHAP_Value", "Base_Value"]:
                results[col] = pd.to_numeric(results[col], errors="raise")
            if not np.isfinite(results[["Feature_Value", "SHAP_Value", "Base_Value"]]).all().all():
                raise ValueError("SHAP CSV contains invalid numerical values.")
            importance = results.assign(Absolute=results["SHAP_Value"].abs()).groupby("Feature", as_index=False)["Absolute"].mean().rename(columns={"Absolute": "Mean Absolute SHAP Value"}).sort_values("Mean Absolute SHAP Value", ascending=False)
            st.metric("Observations analysed", results["Observation"].nunique())
            st.subheader("Feature Importance")
            st.dataframe(importance, hide_index=True)
            st.plotly_chart(px.bar(importance, x="Mean Absolute SHAP Value", y="Feature", orientation="h", title="Gradient Boosting SHAP Importance").update_yaxes(autorange="reversed"), use_container_width=True)
            st.subheader("SHAP Contribution Distribution")
            # Normalise colours separately for each feature because units differ.
            def scale(v):
                span = v.max() - v.min()
                return (v-v.min())/span if span else v*0+0.5
            results["Relative feature value"] = results.groupby("Feature")["Feature_Value"].transform(scale)
            plot_data = results.copy()
            if len(plot_data) > 14000:
                plot_data = plot_data.sample(14000, random_state=42)
            fig = px.scatter(plot_data, x="SHAP_Value", y="Feature", color="Relative feature value", color_continuous_scale=["#008bff", "#ff0051"], range_color=[0,1], hover_data=["Observation", "Feature_Value"], category_orders={"Feature": importance["Feature"].tolist()}, title="SHAP contributions (low to high feature values)")
            fig.update_yaxes(autorange="reversed")
            fig.add_vline(x=0)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Interactive contribution scatter plot; not a density-stacked SHAP beeswarm. Colours are scaled within each feature.")
            st.subheader("Individual Prediction Explanation")
            obs = st.selectbox("Observation", results["Observation"].unique())
            individual = results.loc[results["Observation"] == obs].copy()
            individual = individual.sort_values("SHAP_Value", key=lambda v: v.abs(), ascending=False)
            base = float(individual["Base_Value"].iloc[0])
            prediction = base + individual["SHAP_Value"].sum()
            st.metric("Predicted NO₂", f"{prediction:.3f} µg/m³")
            fig = go.Figure(go.Waterfall(x=["Baseline", *individual["Feature"].tolist(), "Prediction"], y=[base, *individual["SHAP_Value"].tolist(), 0], measure=["absolute", *(["relative"]*len(individual)), "total"]))
            fig.update_layout(title="Individual SHAP waterfall", yaxis_title="NO₂ (µg/m³)")
            st.plotly_chart(fig, use_container_width=True)
            st.write(f"Most influential feature: **{importance.iloc[0]['Feature']}**.")
            st.caption("SHAP contributions explain model predictions, not causal effects.")
            st.download_button("Download SHAP results", shap_path.read_bytes(), "shap_results.csv", "text/csv")
        except Exception as error:
            st.error(f"Unable to display SHAP results: {error}")


# Footer
st.divider()
st.caption("Advanced Data Science (COMP11068) | Predicting NO₂ Concentrations Using Machine Learning")
