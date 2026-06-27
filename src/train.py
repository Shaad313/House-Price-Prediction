from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "house_prices.csv"
MODEL_PATH = BASE_DIR / "models" / "best_house_price_model.pkl"
PLOT_PATH = BASE_DIR / "models" / "model_comparison.png"


def load_and_clean_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    df = df.drop_duplicates()
    df["location"] = df["location"].str.strip().str.title()

    numeric_columns = ["bedrooms", "bathrooms", "area", "parking", "age", "price"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0]
    df = df[df["area"] > 0]
    df = df[df["bedrooms"] > 0]
    df = df[df["bathrooms"] > 0]

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["area_per_bedroom"] = df["area"] / df["bedrooms"]
    df["bathroom_per_bedroom"] = df["bathrooms"] / df["bedrooms"]
    df["is_new_house"] = (df["age"] <= 5).astype(int)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_features = [
        "bedrooms",
        "bathrooms",
        "area",
        "parking",
        "age",
        "area_per_bedroom",
        "bathroom_per_bedroom",
        "is_new_house",
    ]
    categorical_features = ["location"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )


def get_models() -> dict:
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            random_state=42,
            max_depth=8,
        ),
    }

    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            objective="reg:squarederror",
            random_state=42,
        )
    except ImportError:
        print("XGBoost is not installed. Skipping XGBoost model.")

    return models


def evaluate_model(name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(x_test)
    mse = mean_squared_error(y_test, predictions)

    return {
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mse**0.5,
        "R2 Score": r2_score(y_test, predictions),
    }


def save_comparison_plot(results: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.barplot(data=results, x="Model", y="R2 Score", palette="viridis")
    plt.title("House Price Model Comparison")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close()


def main() -> None:
    df = add_features(load_and_clean_data())

    x = df.drop("price", axis=1)
    y = df["price"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
    )

    results = []
    trained_models = {}

    for name, algorithm in get_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", algorithm),
            ]
        )
        pipeline.fit(x_train, y_train)
        trained_models[name] = pipeline
        results.append(evaluate_model(name, pipeline, x_test, y_test))

    results_df = pd.DataFrame(results).sort_values(by="R2 Score", ascending=False)
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    save_comparison_plot(results_df)

    print("\nModel Performance:")
    print(results_df.to_string(index=False))
    print(f"\nBest Model: {best_model_name}")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved comparison chart to: {PLOT_PATH}")


if __name__ == "__main__":
    main()
