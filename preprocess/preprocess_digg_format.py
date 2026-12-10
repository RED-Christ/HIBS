import os
import argparse
import numpy as np
import pandas as pd


def clean_numeric_column(series):
    return series.astype(str).str.replace('"', '', regex=False).str.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--votes_path", type=str, default="data/raw/digg_votes1.csv")
    parser.add_argument("--friends_path", type=str, default="data/raw/digg_friends.csv")
    parser.add_argument("--out_votes", type=str, default="data/formatted/ml_digg_5.csv")
    parser.add_argument("--out_friends", type=str, default="data/formatted/digg_friends_clean.csv")
    parser.add_argument("--anomaly_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_votes), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_friends), exist_ok=True)

    rng = np.random.default_rng(args.seed)

    # digg_votes1 columns:
    # vote_date, voter_id, story_id
    votes = pd.read_csv(
        args.votes_path,
        header=None,
        names=["ts", "user_raw", "story_raw"]
    )

    # digg_friends columns:
    # mutual, friend_date, user_id, friend_id
    friends = pd.read_csv(
        args.friends_path,
        header=None,
        names=["mutual", "ts", "user_raw", "friend_raw"]
    )

    votes["ts"] = clean_numeric_column(votes["ts"]).astype(float)
    votes["user_raw"] = clean_numeric_column(votes["user_raw"]).astype(int)
    votes["story_raw"] = clean_numeric_column(votes["story_raw"]).astype(int)

    friends["mutual"] = clean_numeric_column(friends["mutual"]).astype(int)
    friends["ts"] = clean_numeric_column(friends["ts"]).astype(float)
    friends["user_raw"] = clean_numeric_column(friends["user_raw"]).astype(int)
    friends["friend_raw"] = clean_numeric_column(friends["friend_raw"]).astype(int)

    all_users = pd.concat([
        votes["user_raw"],
        friends["user_raw"],
        friends["friend_raw"]
    ]).unique()

    all_users = sorted(all_users)
    user_map = {u: idx for idx, u in enumerate(all_users)}

    all_stories = sorted(votes["story_raw"].unique())
    story_offset = len(user_map)
    story_map = {s: story_offset + idx for idx, s in enumerate(all_stories)}

    votes["u"] = votes["user_raw"].map(user_map).astype(int)
    votes["i"] = votes["story_raw"].map(story_map).astype(int)

    # Synthetic anomaly injection:
    # anomalous vote = same user and time, but destination story is replaced
    votes["label"] = 0
    n_edges = len(votes)
    n_anom = int(n_edges * args.anomaly_ratio)

    anomaly_indices = rng.choice(n_edges, size=n_anom, replace=False)
    story_ids = np.array(list(story_map.values()))

    for idx in anomaly_indices:
        original_story = int(votes.at[idx, "i"])
        new_story = int(rng.choice(story_ids))
        while new_story == original_story:
            new_story = int(rng.choice(story_ids))

        votes.at[idx, "i"] = new_story
        votes.at[idx, "label"] = 1

    votes = votes.sort_values(["ts"]).reset_index(drop=True)
    votes["idx"] = np.arange(len(votes), dtype=np.int64)

    out_votes = votes[["u", "i", "idx", "label", "ts"]]
    out_votes.to_csv(args.out_votes, index=False)

    friends["u"] = friends["user_raw"].map(user_map).astype(int)
    friends["friend"] = friends["friend_raw"].map(user_map).astype(int)

    out_friends = friends[["u", "friend", "ts", "mutual"]]
    out_friends = out_friends.sort_values(["ts"]).reset_index(drop=True)
    out_friends.to_csv(args.out_friends, index=False)

    print("Saved votes:", args.out_votes, out_votes.shape)
    print("Saved friends:", args.out_friends, out_friends.shape)
    print("Users:", len(user_map))
    print("Stories:", len(story_map))
    print("Max user id:", max(user_map.values()))
    print("Max story id:", max(story_map.values()))
    print("Anomaly ratio:", out_votes["label"].mean())
    print("Labels:", out_votes["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()