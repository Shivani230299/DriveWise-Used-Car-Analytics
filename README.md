# DriveWise: Price Intelligence, Market Segmentation and Smart Recommendations for the UK Used Car Market

**Author:**R.Shivani  
**Live Demo:** [DriveWise App](https://drivewise-used-car-analytics.streamlit.app)

## Project Overview

DriveWise is a machine learning project focused on analysing the UK used car market. It combines used car price prediction, market segmentation and recommendation techniques to provide meaningful insights into used car pricing and vehicle similarities.

The project uses multiple car datasets from different manufacturers and applies data preprocessing, exploratory data analysis, feature engineering, machine learning, clustering and recommendation techniques.

A Streamlit application brings these functionalities together in an interactive interface.

## Project Objectives

- Analyse and integrate used car datasets from multiple manufacturers.
- Explore pricing patterns and relationships between vehicle features.
- Predict used car prices using regression models.
- Explain model predictions using SHAP.
- Identify different used car market segments using K-Means clustering.
- Apply PCA to understand the clustered data in a reduced-dimensional space.
- Develop cluster-based and content-based recommendation systems.
- Build an interactive Streamlit application.

## Dataset Description

The project uses multiple UK used car datasets covering the following manufacturers:

- Audi
- BMW
- Mercedes-Benz
- Ford
- Hyundai
- Skoda
- Toyota
- Vauxhall
- Volkswagen

The integrated master dataset contains **106,266 records and 10 columns** before clustering.

The main features include:

- Model
- Year
- Price
- Transmission
- Mileage
- Fuel Type
- Tax
- Miles Per Gallon (MPG)
- Engine Size
- Brand

## Project Structure

```text
DriveWise-Used-Car-Analytics/
│
├── Data/
│   ├── Raw/
│   ├── Cleaned/
│   └── Processed/
│
├── Models/
│
├── Notebooks/
│   ├── 01_Data_Loading_Inspection_Cleaning_and_Integration.ipynb
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 03_Feature_Engineering_and_Feature_Selection.ipynb
│   ├── 04_Used_Car_Price_Prediction_and_Model_Optimization.ipynb
│   ├── 05_Model_Explainability_using_SHAP.ipynb
│   ├── 06_Market_Segmentation_and_PCA.ipynb
│   ├── 07_Recommendation_System.ipynb
│   ├── 08_Save_Regression_Preprocessor.ipynb
│   └── app.py
│
├── README.md
└── requirements.txt
```

## Project Workflow

### 1. Data Loading, Inspection, Cleaning and Integration

Loaded the individual manufacturer datasets, inspected their structure, handled data inconsistencies and duplicates, and integrated them into a master dataset.

### 2. Exploratory Data Analysis

Performed univariate and bivariate analysis to understand numerical distributions, categorical features, price patterns and relationships between variables.

### 3. Feature Engineering and Feature Selection

Created the `car_age` feature, performed categorical encoding and numerical imputation, and analysed feature importance to understand the contribution of individual features.

### 4. Used Car Price Prediction and Model Optimization

Developed and evaluated three regression models:

- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

Applied hyperparameter tuning and compared model performance using evaluation metrics.

**Selected model:** Tuned Random Forest Regressor.

**Test performance:**

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | £1,149.68 |
| R² Score | 0.9639 |

The Random Forest model was selected based on its lower Mean Absolute Error.

### 5. Model Explainability Using SHAP

Applied SHAP (SHapley Additive exPlanations) to understand how individual features contribute to model predictions and to interpret the model's behaviour.

### 6. Market Segmentation and PCA

Applied K-Means clustering to group used cars into four market segments.

Used PCA (Principal Component Analysis) to reduce the feature dimensions for visualising and understanding the clustering structure.

The first two principal components explained approximately **51.94% of the variance**.

### 7. Recommendation System

Developed two recommendation approaches:

- **Cluster-Based Recommendations:** Recommends vehicles from the same market segment, prioritising cars with prices close to the predicted price.
- **Content-Based Recommendations:** Uses cosine similarity to identify vehicles with similar characteristics.

### 8. Save Regression Preprocessor

Saved the regression preprocessor separately so that the same feature transformation can be applied when making predictions on new user inputs.

## Streamlit Application

Developed a Streamlit application to bring the project functionalities together.

The application provides:

- Used car price prediction.
- Market segment identification.
- Cluster-based vehicle recommendations.
- Content-based vehicle recommendations.

The application has been run and tested locally. It has not yet been deployed online.

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Joblib
- Streamlit

## Key Outcomes

- Integrated 106,266 used car records into a master dataset.
- Developed and evaluated regression models for used car price prediction.
- Achieved an MAE of approximately £1,149.68 with the selected Random Forest model.
- Identified four used car market segments using K-Means.
- Developed two complementary recommendation approaches.
- Built a locally running Streamlit application integrating prediction, segmentation and recommendations.

## Author

**Shivani**

**Project:** DriveWise – Price Intelligence, Market Segmentation and Smart Recommendations for the UK Used Car Market.
**GitHub Repository:** [DriveWise-Used-Car-Analytics](https://github.com/Shivani230299/DriveWise-Used-Car-Analytics)
