# House Price Prediction

This is a college machine learning project that predicts house prices using common housing features.

## Features Used

- Number of bedrooms
- Bathrooms
- Area in square feet
- Parking spaces
- Location
- Age of house

## Algorithms Used

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

The training script compares all available models and saves the best one.

## Project Structure

```text
HousePricePrediction/
  data/
    house_prices.csv
  models/
    best_house_price_model.pkl
  src/
    train.py
    predict.py
  requirements.txt
  README.md
```

## How To Run In VS Code

1. Open this folder in VS Code:

   ```powershell
   code C:\Users\razat\OneDrive\Desktop\50\HousePricePrediction
   ```

2. Open a terminal in VS Code and create a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install required packages:

   ```powershell
   py -m pip install -r requirements.txt
   ```

4. Train the models:

   ```powershell
   py src\train.py
   ```

5. Predict a house price:

   ```powershell
   py src\predict.py --bedrooms 3 --bathrooms 2 --area 1450 --parking 1 --location Suburban --age 8
   ```

## What This Project Demonstrates

- Regression problem solving
- Data cleaning
- Feature engineering
- Categorical encoding
- Model comparison
- Model saving and loading
- Real-time prediction using command-line input

## Notes

If XGBoost is not installed, install the requirements again. The training script will still run Linear Regression and Random Forest even if XGBoost is unavailable.
