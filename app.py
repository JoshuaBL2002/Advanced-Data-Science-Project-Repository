# Add the upload controls without modifying existing dashboard filters.
st.sidebar.divider()
st.sidebar.header("Upload CSV Dataset")
st.sidebar.caption("Upload compatible ASE measurements to estimate reference NO₂.")
uploaded_file = st.sidebar.file_uploader(
    "Choose a CSV file", type=["csv"], key="prediction_csv"
)

# Use the same seven features and order as Colab Section 4.1.
prediction_features = [
    "ASE_NO2", "ASE_NO", "ASE_CO", "ASE_Ox", "ASE_T", "ASE_HR", "ASE_PA"
]
pipeline_path = DATA_FOLDER / "gradient_boosting_pipeline.joblib"

# Load only the trusted pipeline exported from our own notebook.
@st.cache_resource
def load_prediction_pipeline(path, modified_time):
    return joblib.load(path)

if uploaded_file is not None:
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


# ============================================================
# SECTION 6.10 - MACHINE LEARNING PIPELINE VISUALISATION
# ============================================================

st.sidebar.divider()
st.sidebar.header("Machine Learning Pipeline")
st.sidebar.caption("Stages used to generate NO₂ predictions.")

# Define the stages of the existing prediction workflow.
pipeline_steps = [
    ("📂 CSV Upload", "Import sensor measurements"),
    ("🔍 Data Validation", "Check required columns"),
    ("⚙️ Data Preprocessing", "Convert numerical values"),
    ("🧹 Median Imputation", "Handle missing values"),
    ("🧠 Gradient Boosting", "Apply trained model"),
    ("📊 NO₂ Predictions", "Generate predictions"),
    ("💾 Export Results", "Download prediction CSV")
]

# Display each stage in a separate sidebar container.
for index, (title, description) in enumerate(pipeline_steps):
    with st.sidebar.container(border=True):
        st.markdown(f"**{index + 1}. {title}**")
        st.caption(description)

    # Display a downward arrow between consecutive stages.
    if index < len(pipeline_steps) - 1:
        st.sidebar.markdown(
            "<div style='text-align:center;'>↓</div>",
            unsafe_allow_html=True
        )
