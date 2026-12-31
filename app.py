
# Import required libraries

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity


# Configure Streamlit page

st.set_page_config(
    page_title="DriveWise - Used Car Analytics",
    page_icon="🚗",
    layout="wide"
)


# Display project title and introduction

st.title("🚗 DriveWise")

st.subheader(
    "Used Car Price Prediction, Market Segmentation & Smart Recommendations"
)

st.write(
    "An intelligent application to predict used car prices "
    "and discover similar vehicles using machine learning."
)


# Define project directory paths

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "Data"
CLEANED_DIR = DATA_DIR / "Cleaned"
PROCESSED_DIR = DATA_DIR / "Processed"
MODELS_DIR = BASE_DIR / "Models"


# Define paths for saved model files

REGRESSION_MODEL_PATH = MODELS_DIR / "best_random_forest_model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"

KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_final.pkl"
CLUSTER_ENCODER_PATH = MODELS_DIR / "cluster_encoder.pkl"
CLUSTER_SCALER_PATH = MODELS_DIR / "cluster_scaler.pkl"
CLUSTER_FEATURES_PATH = MODELS_DIR / "cluster_selected_features.pkl"

CONTENT_FEATURES_PATH = MODELS_DIR / "content_features.pkl"


# Define path for clustered dataset

CLUSTERED_DATA_PATH = PROCESSED_DIR / "drivewise_clustered_cars.csv"


# Load the trained regression model

regression_model = joblib.load(REGRESSION_MODEL_PATH)

# Load the regression preprocessor

preprocessor = joblib.load(PREPROCESSOR_PATH)

# Load the K-Means clustering model

kmeans_model = joblib.load(KMEANS_MODEL_PATH)

# Load the clustering encoder and scaler

cluster_encoder = joblib.load(CLUSTER_ENCODER_PATH)

cluster_scaler = joblib.load(CLUSTER_SCALER_PATH)

# Load selected clustering features

cluster_features = joblib.load(CLUSTER_FEATURES_PATH)

# Load content-based recommendation features

content_features = joblib.load(CONTENT_FEATURES_PATH)

# Load the clustered car dataset

clustered_df = pd.read_csv(CLUSTERED_DATA_PATH)

# Display successful loading message

st.success("All models and datasets loaded successfully!")


# Verify loaded dataset and feature dimensions

st.write("### Model and Dataset Information")

st.write(
    "Regression Preprocessor Features:",
    len(preprocessor.get_feature_names_out())
)

st.write("Clustering Features:", cluster_features)

st.write(
    "Content-Based Feature Matrix Shape:",
    content_features.shape
)

st.write("Clustered Dataset Shape:", clustered_df.shape)


# Create user input section

st.header("Enter Your Car Details")


# Create a form to collect car details

with st.form("car_details_form"):

    brand = st.selectbox(
        "Select Brand",
        sorted(clustered_df["brand"].dropna().unique())
    )

    model = st.selectbox(
        "Select Model",
        sorted(clustered_df["model"].dropna().unique())
    )

    year = st.number_input(
        "Manufacturing Year",
        min_value=int(clustered_df["year"].min()),
        max_value=int(clustered_df["year"].max()),
        value=int(clustered_df["year"].median())
    )

    mileage = st.number_input(
        "Mileage",
        min_value=0,
        max_value=500000,
        value=int(clustered_df["mileage"].median())
    )

    transmission = st.selectbox(
        "Transmission",
        sorted(clustered_df["transmission"].dropna().unique())
    )

    fuel_type = st.selectbox(
        "Fuel Type",
        sorted(clustered_df["fuelType"].dropna().unique())
    )

    tax = st.number_input(
        "Tax (£)",
        min_value=0,
        max_value=1000,
        value=int(clustered_df["tax"].median())
    )

    mpg = st.number_input(
        "Miles Per Gallon (MPG)",
        min_value=0.0,
        max_value=200.0,
        value=float(clustered_df["mpg"].median())
    )

    engine_size = st.number_input(
        "Engine Size (L)",
        min_value=0.0,
        max_value=10.0,
        value=float(clustered_df["engineSize"].median())
    )

    submitted = st.form_submit_button(
        "Predict Price & Get Recommendations"
    )


# Execute predictions and recommendations after form submission

if submitted:

    # Create a DataFrame from user input

    car_input = pd.DataFrame({
        "model": [model],
        "year": [year],
        "transmission": [transmission],
        "mileage": [mileage],
        "fuelType": [fuel_type],
        "tax": [tax],
        "mpg": [mpg],
        "engineSize": [engine_size],
        "brand": [brand]
    })


    # Create car age feature

    car_input["car_age"] = 2020 - car_input["year"]


    # Transform input using the saved preprocessor

    processed_input = preprocessor.transform(car_input)


    # Predict the car price using the trained model

    predicted_price = regression_model.predict(processed_input)[0]


    # Display predicted price

    st.subheader("Predicted Car Price")

    st.success(f"Estimated Price: £{predicted_price:,.2f}")


    # Predict market segment using K-Means

    # Select features required for clustering

    cluster_input = car_input[cluster_features]


    # Separate numerical and categorical features

    numerical_features = [
        "year", "mileage", "tax", "mpg", "engineSize"
    ]

    categorical_features = [
        "transmission", "fuelType", "brand"
    ]


    # Apply saved encoder and scaler

    encoded_input = cluster_encoder.transform(
        cluster_input[categorical_features]
    )

    scaled_input = cluster_scaler.transform(
        cluster_input[numerical_features]
    )


    # Combine numerical and categorical features

    cluster_processed_input = np.hstack(
        [scaled_input, encoded_input]
    )


    # Predict cluster

    predicted_cluster = kmeans_model.predict(
        cluster_processed_input
    )[0]


    # Display market segment

    st.subheader("Market Segmentation")

    st.success(
        f"Your car belongs to Market Segment {predicted_cluster}"
    )


    # Generate cluster-based recommendations

    cluster_recommendations = clustered_df[
        clustered_df["cluster"] == predicted_cluster
    ].copy()


    # Calculate price difference

    cluster_recommendations["price_difference"] = abs(
        cluster_recommendations["price"] - predicted_price
    )


    # Select top 5 recommendations

    cluster_recommendations = cluster_recommendations.sort_values(
        by="price_difference"
    ).head(5)


    # Content-based recommendations using cosine similarity

    similarity_scores = cosine_similarity(
        cluster_processed_input,
        content_features
    )[0]


    # Identify the exact input car in the dataset

    same_car_mask = (
        (clustered_df["brand"] == brand) &
        (clustered_df["model"] == model) &
        (clustered_df["year"] == year) &
        np.isclose(clustered_df["mileage"], mileage) &
        (clustered_df["transmission"] == transmission) &
        (clustered_df["fuelType"] == fuel_type) &
        np.isclose(clustered_df["tax"], tax) &
        np.isclose(clustered_df["mpg"], mpg) &
        np.isclose(clustered_df["engineSize"], engine_size)
    )


    # Exclude the exact input car from recommendations

    similarity_scores[same_car_mask.to_numpy()] = -1


    # Get indices of top 5 similar cars

    top_indices = np.argsort(similarity_scores)[::-1][:5]


    # Retrieve recommended cars

    content_recommendations = clustered_df.iloc[top_indices].copy()


    # Add similarity scores

    content_recommendations["similarity_score"] = (
        similarity_scores[top_indices]
    )


    # Display both recommendation systems side by side

    st.header("Smart Car Recommendations")

    col1, col2 = st.columns(2)


    # Display cluster-based recommendations

    with col1:

        st.subheader("Cluster-Based Recommendations")

        st.dataframe(
            cluster_recommendations[
                ["brand", "model", "year", "price", "mileage"]
            ].reset_index(drop=True)
        )


    # Display content-based recommendations

    with col2:

        st.subheader("Content-Based Recommendations")

        st.dataframe(
            content_recommendations[
                [
                    "brand",
                    "model",
                    "year",
                    "price",
                    "mileage",
                    "similarity_score"
                ]
            ].reset_index(drop=True)
        )
