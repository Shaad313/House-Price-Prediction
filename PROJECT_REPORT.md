# House Price Prediction - Project Report

## Aim

The aim of this project is to predict the selling price of a house based on important property features such as bedrooms, bathrooms, area, parking, location, and age of the house.

## Problem Statement

House prices depend on many factors. This project uses machine learning regression algorithms to learn patterns from previous house data and predict the price of a new house.

## Dataset

The dataset contains the following columns:

| Column | Description |
| --- | --- |
| bedrooms | Number of bedrooms in the house |
| bathrooms | Number of bathrooms in the house |
| area | Area of the house in square feet |
| parking | Number of parking spaces |
| location | Area type such as Rural, Suburban, Urban, Downtown, or Premium |
| age | Age of the house in years |
| price | Actual house price |

## Data Cleaning

The project performs the following cleaning steps:

- Removes duplicate records
- Converts numeric columns to proper numeric data types
- Removes invalid values such as zero area or zero price
- Standardizes location names
- Handles missing values using median or most frequent values

## Feature Engineering

Extra features are created to improve prediction accuracy:

- `area_per_bedroom`: area divided by number of bedrooms
- `bathroom_per_bedroom`: bathrooms divided by number of bedrooms
- `is_new_house`: marks houses that are 5 years old or newer

## Algorithms Used

### Linear Regression

Linear Regression learns a straight-line relationship between input features and house price. It is simple, fast, and easy to explain.

### Random Forest Regressor

Random Forest builds many decision trees and combines their predictions. It can handle non-linear relationships better than simple linear models.

### XGBoost Regressor

XGBoost is a powerful boosting algorithm that builds trees sequentially and improves errors from previous trees.

## Model Evaluation

The models are evaluated using:

- MAE: Mean Absolute Error
- RMSE: Root Mean Squared Error
- R2 Score: Measures how well the model explains the variation in price

In the sample run, Linear Regression performed best on this small dataset.

## Conclusion

This project successfully demonstrates how regression algorithms can be used for house price prediction. It includes data cleaning, feature engineering, model training, model comparison, saving the best model, and predicting prices for new house details.
