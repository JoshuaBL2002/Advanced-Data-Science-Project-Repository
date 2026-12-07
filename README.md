# Advanced Data Science Project (B01744689)

Predicting (NO₂) concentrations using low-cost air quality sensors and machine learning.

## Dataset
Air quality low-cost sensors and monitoring stations NO2 raw dataset in Rouen (France).zip
- Nine ASE air quality sensor datasets.
- 30,219 original observations.
- 28,739 observations following data preprocessing.
- SUD3 and QDP reference monitoring stations.
- Seven independent variables and one dependent variable (Reference_NO2).


## Technologies
- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Plotly
- SHAP
- Joblib
- Streamlit
- GitHub

## Project Objectives
- Explore and preprocess air quality data.
- Train and compare regression models.
- Evaluate prediction accuracy.
- Develop an interactive Streamlit dashboard.

  ## Machine Learning Regression Models

- Simple Linear Regression
- Multiple Linear Regression
- Random Forest Regression
- Gradient Boosting Regression

1. Download the attached colab `ipynb` notebook file and then open the project `.ipynb` notebook in [Google Colab](https://colab.research.google.com/).
2. Run Section 1.1.1 to install import the required libraries.
3. Upload the correct ZIP folder containing all nine ASE CSV files in Section 1.1.2.
4. Run Section 1.1.3 to extract and validate the datasets.
5. 5. Execute all the remaining cells in order, from top to bottom, to complete preprocessing, exploratory data analysis, model training, evaluation and SHAP analysis.

(If the Colab runtime is reset at anytime, upload the datasets again and rerun the notebook.)

## 2. Running Streamlit locally

1. Before running Streamlit can be ran locally, ensure Python is installed. Download or clone the repository and open a terminal in the project folder.
2. Install the dependencies : `pip install -r requirements.txt`
3. Launch the dashboard: `streamlit run app.py`
`
(The dashboard should open in your browser at `http://localhost:8501`.)

## 3.  List of the required files (on the GitHub Reporsitory)

- `app.py` and `requirements.txt` in the repository root.
- Nine original sensor CSV files in `data/`: ASE4, ASE5, ASE6, ASE7, ASE8, ASE10, ASE11, ASE12 and ASE13 (each with a `.csv`    extension).
- `data/model_results.csv`
- `data/gradient_boosting_pipeline.joblib`
- `data/shap_results.csv`

(Use the same scikit-learn version as the notebook when loading the saved pipeline.)

## 4. Online dashboard

[Open the Streamlit dashboard](https://advanced-data-science-project-repository-fd4prsxbabqgagxjh9tww.streamlit.app/)

The Steamlit dashboard allows users to explore the data analysis in an interactive way sensor measurements, compare model performance, upload compatible CSV files for NO₂ predictions and view SHAP explanations. It uses saved results and a fitted model rather than retraining models.

