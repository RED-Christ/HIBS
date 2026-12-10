import os
import argparse
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/raw/Labelled_Yelp.csv")
    parser.add_argument("--output", type=str, default="data/formatted/ml_yelp.csv")
    parser.add_argument("--offset_items", action="store_true", default=True)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    df = pd.read_csv(args.input)

    required_cols = ["User_id", "Product_id", "Date", "Label"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in Yelp file: {missing}")

    df["ts"] = pd.to_datetime(df["Date"], errors="coerce").astype("int64") // 10**9
    df = df.dropna(subset=["ts"]).reset_index(drop=True)

    # Yelp convention: -1 = anomaly/fraud, 1 = normal
    df["label"] = df["Label"].apply(lambda x: 1 if int(x) == -1 else 0)

    df = df.sort_values(["ts"]).reset_index(drop=True)

    unique_users = sorted(df["User_id"].unique())
    user_map = {u: idx for idx, u in enumerate(unique_users)}

    unique_items = sorted(df["Product_id"].unique())
    item_offset = len(unique_users) if args.offset_items else 0
    item_map = {it: item_offset + idx for idx, it in enumerate(unique_items)}

    df["u"] = df["User_id"].map(user_map).astype(int)
    df["i"] = df["Product_id"].map(item_map).astype(int)
    df["idx"] = np.arange(len(df), dtype=np.int64)

    out = df[["u", "i", "idx", "label", "ts"]]
    out.to_csv(args.output, index=False)

    print("Saved:", args.output, out.shape)
    print("Users:", len(unique_users))
    print("Items:", len(unique_items))
    print("Max user id:", out["u"].max())
    print("Max item id:", out["i"].max())
    print("Labels:", out["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()