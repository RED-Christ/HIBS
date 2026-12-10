import os
import json
import pickle
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm


class MOOCPreprocessor:
    """
    MOOC preprocessing:
    - AER-style last interaction per user
    - source-side behavior: user -> previous items
    - destination-side behavior: item <- previous users
    - local structural features
    """

    def __init__(
        self,
        input_path,
        output_path,
        history_len=20,
        user_neighbor_len=10,
        item_neighbor_len=10,
        train_ratio=0.6,
        val_ratio=0.2,
        seed=42,
    ):
        self.input_path = input_path
        self.output_path = output_path
        self.history_len = history_len
        self.user_neighbor_len = user_neighbor_len
        self.item_neighbor_len = item_neighbor_len
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed

    @staticmethod
    def pad_or_trim(seq, max_len, pad_value):
        if len(seq) >= max_len:
            return list(seq[-max_len:])
        return [pad_value] * (max_len - len(seq)) + list(seq)

    @staticmethod
    def compute_time_gaps(ts_seq):
        if len(ts_seq) == 0:
            return []
        gaps = [0.0]
        for k in range(1, len(ts_seq)):
            gaps.append(float(ts_seq[k] - ts_seq[k - 1]))
        return gaps

    @staticmethod
    def recency_weighted_count(times, current_t, tau=1000.0):
        if len(times) == 0:
            return 0.0
        return float(sum(np.exp(-max(0.0, current_t - t) / tau) for t in times))

    def split_users(self, users):
        rng = np.random.default_rng(self.seed)
        users = np.array(sorted(list(users)))
        rng.shuffle(users)

        n = len(users)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)

        train_users = set(users[:n_train].tolist())
        val_users = set(users[n_train:n_train + n_val].tolist())
        test_users = set(users[n_train + n_val:].tolist())

        return train_users, val_users, test_users

    def build_samples(self):
        df = pd.read_csv(self.input_path)
        required = {"u", "i", "idx", "label", "ts"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        df = df.sort_values(["ts", "idx"]).reset_index(drop=True)

        user_to_rows = defaultdict(list)
        for row_id, row in df.iterrows():
            user_to_rows[int(row["u"])].append(row_id)

        valid_users = [u for u, rows in user_to_rows.items() if len(rows) >= 2]
        train_users, val_users, test_users = self.split_users(valid_users)

        user_target_row = {}
        for u in valid_users:
            rows = sorted(user_to_rows[u], key=lambda r: (df.iloc[r]["ts"], df.iloc[r]["idx"]))
            user_target_row[u] = rows[-1]

        target_row_to_user = {r: u for u, r in user_target_row.items()}

        user_hist_items = defaultdict(list)       # u -> [(item, ts)]
        item_hist_users = defaultdict(list)       # i -> [(user, ts)]
        pair_hist = defaultdict(list)             # (u, i) -> [ts]

        train_samples, val_samples, test_samples = [], [], []

        for row_id, row in tqdm(df.iterrows(), total=len(df), desc="MOOC preprocessing"):
            u = int(row["u"])
            i = int(row["i"])
            label = int(row["label"])
            ts = float(row["ts"])
            edge_idx = int(row["idx"])

            if row_id in target_row_to_user:
                past_user_events = user_hist_items[u]
                past_item_events = item_hist_users[i]

                if len(past_user_events) >= 1:
                    # Source-side behavior
                    hist_items = [it for it, _ in past_user_events]
                    hist_ts = [t for _, t in past_user_events]

                    hist_items = self.pad_or_trim(hist_items, self.history_len, 0)
                    hist_ts = self.pad_or_trim(hist_ts, self.history_len, 0.0)
                    hist_gaps = self.pad_or_trim(self.compute_time_gaps(hist_ts), self.history_len, 0.0)

                    # Destination-side behavior
                    hist_users = [uu for uu, _ in past_item_events]
                    hist_users_ts = [t for _, t in past_item_events]

                    hist_users = self.pad_or_trim(hist_users, self.history_len, 0)
                    hist_users_ts = self.pad_or_trim(hist_users_ts, self.history_len, 0.0)
                    hist_user_gaps = self.pad_or_trim(
                        self.compute_time_gaps(hist_users_ts),
                        self.history_len,
                        0.0,
                    )

                    # Local structure
                    user_neighbor_items = self.pad_or_trim(
                        [it for it, _ in past_user_events],
                        self.user_neighbor_len,
                        0,
                    )
                    item_neighbor_users = self.pad_or_trim(
                        [uu for uu, _ in past_item_events],
                        self.item_neighbor_len,
                        0,
                    )

                    deg_u = len(past_user_events)
                    deg_i = len(past_item_events)

                    user_event_times = [t for _, t in past_user_events]
                    item_event_times = [t for _, t in past_item_events]

                    rw_deg_u = self.recency_weighted_count(user_event_times, ts)
                    rw_deg_i = self.recency_weighted_count(item_event_times, ts)

                    pair_times = pair_hist[(u, i)]
                    pair_count = len(pair_times)
                    time_since_last_pair = 0.0 if pair_count == 0 else ts - pair_times[-1]

                    distinct_user_items = len(set(user_neighbor_items) - {0})
                    distinct_item_users = len(set(item_neighbor_users) - {0})

                    recent_user_items = set(x for x in user_neighbor_items if x != 0)
                    recent_item_users = set(x for x in item_neighbor_users if x != 0)

                    local_edge_count = 0
                    if recent_user_items and recent_item_users:
                        for uu in recent_item_users:
                            uu_items = {it for it, _ in user_hist_items[uu]}
                            local_edge_count += len(recent_user_items.intersection(uu_items))

                    possible_edges = max(1, len(recent_item_users) * max(1, len(recent_user_items)))
                    density_proxy = float(local_edge_count) / float(possible_edges)

                    activity_ratio_ui = float(deg_u) / float(deg_i + 1e-6)
                    repeated_pair_ratio = float(pair_count) / float(deg_u + 1e-6)

                    structural_feats = [
                        float(deg_u),
                        float(deg_i),
                        float(rw_deg_u),
                        float(rw_deg_i),
                        float(pair_count),
                        float(time_since_last_pair),
                        float(distinct_user_items),
                        float(distinct_item_users),
                        float(density_proxy),
                        float(activity_ratio_ui),
                        float(repeated_pair_ratio),
                    ]

                    sample = {
                        "user_id": u,
                        "target_item": i,
                        "target_ts": ts,
                        "target_edge_idx": edge_idx,
                        "label": label,

                        "history_items": hist_items,
                        "history_ts": hist_ts,
                        "history_gaps": hist_gaps,

                        "history_users": hist_users,
                        "history_users_ts": hist_users_ts,
                        "history_user_gaps": hist_user_gaps,

                        "user_neighbor_items": user_neighbor_items,
                        "item_neighbor_users": item_neighbor_users,

                        "friend_users": [0] * 10,
                        "friend_recent_items": [0] * 10,

                        "structural_feats": structural_feats,
                    }

                    if u in train_users:
                        train_samples.append(sample)
                    elif u in val_users:
                        val_samples.append(sample)
                    else:
                        test_samples.append(sample)

            user_hist_items[u].append((i, ts))
            item_hist_users[i].append((u, ts))
            pair_hist[(u, i)].append(ts)

        train_labels = [s["label"] for s in train_samples]

        metadata = {
            "num_rows": len(df),
            "num_users": int(df["u"].nunique()),
            "num_items": int(df["i"].nunique()),
            "max_user_id": int(df["u"].max()),
            "max_item_id": int(df["i"].max()),
            "history_len": self.history_len,
            "user_neighbor_len": self.user_neighbor_len,
            "item_neighbor_len": self.item_neighbor_len,
            "friend_len": 10,
            "friend_item_len": 10,
            "num_structural_feats": 11,
            "num_train": len(train_samples),
            "num_val": len(val_samples),
            "num_test": len(test_samples),
            "num_pos": int(sum(train_labels)),
            "num_neg": int(len(train_labels) - sum(train_labels)),
            "sampling": "last_interaction_per_user",
            "seed": self.seed,
        }

        return {"train": train_samples, "val": val_samples, "test": test_samples, "metadata": metadata}

    def run(self):
        obj = self.build_samples()
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)

        with open(self.output_path, "wb") as f:
            pickle.dump(obj, f)

        meta_path = os.path.splitext(self.output_path)[0] + "_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(obj["metadata"], f, indent=2)

        print("Saved:", self.output_path)
        print(json.dumps(obj["metadata"], indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/formatted/ml_mooc.csv")
    parser.add_argument("--output", type=str, default="data/processed/hybrid_mooc.pkl")
    parser.add_argument("--history_len", type=int, default=20)
    parser.add_argument("--user_neighbor_len", type=int, default=10)
    parser.add_argument("--item_neighbor_len", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    preprocessor = MOOCPreprocessor(
        input_path=args.input,
        output_path=args.output,
        history_len=args.history_len,
        user_neighbor_len=args.user_neighbor_len,
        item_neighbor_len=args.item_neighbor_len,
        seed=args.seed,
    )
    preprocessor.run()


if __name__ == "__main__":
    main()