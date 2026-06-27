from argparse import ArgumentParser
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "best_house_price_model.pkl"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["area_per_bedroom"] = df["area"] / df["bedrooms"]
    df["bathroom_per_bedroom"] = df["bathrooms"] / df["bedrooms"]
    df["is_new_house"] = (df["age"] <= 5).astype(int)
    return df


def parse_args():
    parser = ArgumentParser(description="Predict house price using the trained model.")
    parser.add_argument("--bedrooms", type=int, required=True)
    parser.add_argument("--bathrooms", type=int, required=True)
    parser.add_argument("--area", type=float, required=True, help="Area in square feet")
    parser.add_argument("--parking", type=int, required=True)
    parser.add_argument("--location", type=str, required=True)
    parser.add_argument("--age", type=float, required=True, help="Age of the house in years")
    return parser.parse_args()


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run 'py src\\train.py' before prediction."
        )

    args = parse_args()
    model = joblib.load(MODEL_PATH)

    input_data = pd.DataFrame(
        [
            {
                "bedrooms": args.bedrooms,
                "bathrooms": args.bathrooms,
                "area": args.area,
                "parking": args.parking,
                "location": args.location.strip().title(),
                "age": args.age,
            }
        ]
    )

    input_data = add_features(input_data)
    predicted_price = model.predict(input_data)[0]

    print(f"Predicted House Price: ${predicted_price:,.2f}")


if __name__ == "__main__":
    main()
