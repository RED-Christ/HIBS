import os
import argparse
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/raw/mooc.csv")
    parser.add_argument("--output", type=str, default="data/formatted/ml_mooc.csv")
    parser.add_argument("--features_output", type=str, default="data/formatted/ml_mooc.npy")
    parser.add_argument("--offset_items", action="store_true", default=True)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    df = pd.read_csv(args.input)

    required_cols = [
        "user_id", "item_id", "timestamp", "state_label",
        "features_1", "features_2", "features_3", "features_4"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in MOOC file: {missing}")

    df = df.sort_values(["timestamp"]).reset_index(drop=True)

    unique_users = sorted(df["user_id"].unique())
    user_map = {u: idx for idx, u in enumerate(unique_users)}

    unique_items = sorted(df["item_id"].unique())
    item_offset = len(unique_users) if args.offset_items else 0
    item_map = {it: item_offset + idx for idx, it in enumerate(unique_items)}

    df["u"] = df["user_id"].map(user_map).astype(int)
    df["i"] = df["item_id"].map(item_map).astype(int)
    df["idx"] = np.arange(len(df), dtype=np.int64)
    df["label"] = df["state_label"].astype(int)
    df["ts"] = df["timestamp"].astype(float)

    out = df[["u", "i", "idx", "label", "ts"]]
    out.to_csv(args.output, index=False)

    feat_cols = ["features_1", "features_2", "features_3", "features_4"]
    feats = df[feat_cols].astype(np.float32).to_numpy()
    np.save(args.features_output, feats)

    print("Saved:", args.output, out.shape)
    print("Saved features:", args.features_output, feats.shape)
    print("Users:", len(unique_users))
    print("Items:", len(unique_items))
    print("Max user id:", out["u"].max())
    print("Max item id:", out["i"].max())
    print("Labels:", out["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()