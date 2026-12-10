import os
import json
import pickle
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm


class YelpPreprocessor:
    """
    Yelp preprocessing:
    - all-edge samples
    - source-side behavior
    - destination-side behavior
    - fraud-oriented structural features
    """

    def __init__(
        self,
        input_path,
        output_path,
        history_len=20,
        user_neighbor_len=10,
        item_neighbor_len=10,
        recent_window_seconds=30 * 24 * 3600,
        train_ratio=0.6,
        val_ratio=0.2,
        min_user_history=1,
        min_item_history=1,
        seed=42,
    ):
        self.input_path = input_path
        self.output_path = output_path
        self.history_len = history_len
        self.user_neighbor_len = user_neighbor_len
        self.item_neighbor_len = item_neighbor_len
        self.recent_window_seconds = recent_window_seconds
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.min_user_history = min_user_history
        self.min_item_history = min_item_history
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
    def safe_mean(values):
        return float(np.mean(values)) if len(values) > 0 else 0.0

    @staticmethod
    def safe_std(values):
        return float(np.std(values)) if len(values) > 0 else 0.0

    def count_recent_times(self, times, current_t):
        count = 0
        for t in reversed(times):
            if current_t - t <= self.recent_window_seconds:
                count += 1
            else:
                break
        return count

    def split_by_time(self, samples):
        samples = sorted(samples, key=lambda x: x["target_ts"])
        n = len(samples)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)
        return samples[:n_train], samples[n_train:n_train + n_val], samples[n_train + n_val:]

    def build_samples(self):
        df = pd.read_csv(self.input_path)
        required = {"u", "i", "idx", "label", "ts"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        df = df.sort_values(["ts", "idx"]).reset_index(drop=True)

        user_hist = defaultdict(list)      # u -> [(ts, item, label)]
        item_hist = defaultdict(list)      # i -> [(ts, user, label)]
        pair_hist = defaultdict(list)      # (u, i) -> [(ts, label)]

        samples = []

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Yelp preprocessing"):
            u = int(row["u"])
            i = int(row["i"])
            label = int(row["label"])
            ts = float(row["ts"])
            edge_idx = int(row["idx"])

            past_user_events = user_hist[u]
            past_item_events = item_hist[i]
            past_pair_events = pair_hist[(u, i)]

            if len(past_user_events) >= self.min_user_history and len(past_item_events) >= self.min_item_history:
                hist_items = [it for _, it, _ in past_user_events]
                hist_ts = [t for t, _, _ in past_user_events]
                hist_items = self.pad_or_trim(hist_items, self.history_len, 0)
                hist_ts = self.pad_or_trim(hist_ts, self.history_len, 0.0)
                hist_gaps = self.pad_or_trim(self.compute_time_gaps(hist_ts), self.history_len, 0.0)

                hist_users = [uu for _, uu, _ in past_item_events]
                hist_users_ts = [t for t, _, _ in past_item_events]
                hist_users = self.pad_or_trim(hist_users, self.history_len, 0)
                hist_users_ts = self.pad_or_trim(hist_users_ts, self.history_len, 0.0)
                hist_user_gaps = self.pad_or_trim(self.compute_time_gaps(hist_users_ts), self.history_len, 0.0)

                user_neighbor_items = self.pad_or_trim(
                    [it for _, it, _ in past_user_events],
                    self.user_neighbor_len,
                    0,
                )
                item_neighbor_users = self.pad_or_trim(
                    [uu for _, uu, _ in past_item_events],
                    self.item_neighbor_len,
                    0,
                )

                user_times = [t for t, _, _ in past_user_events]
                user_labels = [lab for _, _, lab in past_user_events]
                item_times = [t for t, _, _ in past_item_events]
                item_labels = [lab for _, _, lab in past_item_events]
                pair_times = [t for t, _ in past_pair_events]
                pair_labels = [lab for _, lab in past_pair_events]

                user_total = len(past_user_events)
                user_recent = self.count_recent_times(user_times, ts)
                user_since_last = ts - user_times[-1] if user_times else 0.0
                user_recent_times = user_times[-self.history_len:]
                user_gaps = np.diff(user_recent_times) if len(user_recent_times) > 1 else np.array([])

                item_total = len(past_item_events)
                item_recent = self.count_recent_times(item_times, ts)
                item_since_last = ts - item_times[-1] if item_times else 0.0

                pair_count = len(past_pair_events)
                pair_since_last = ts - pair_times[-1] if pair_times else 0.0

                recent_user_items = [x for x in user_neighbor_items if x != 0]
                recent_item_users = [x for x in item_neighbor_users if x != 0]

                local_user_side_ratios = []
                for item_id in recent_user_items:
                    hist = item_hist[item_id]
                    if len(hist) > 0:
                        local_user_side_ratios.append(sum(l for _, _, l in hist) / len(hist))

                local_item_side_ratios = []
                for user_id in recent_item_users:
                    hist = user_hist[user_id]
                    if len(hist) > 0:
                        local_item_side_ratios.append(sum(l for _, _, l in hist) / len(hist))

                recent_user_items_set = set(recent_user_items)
                recent_item_users_set = set(recent_item_users)

                local_edge_count = 0
                if recent_user_items_set and recent_item_users_set:
                    for uu in recent_item_users_set:
                        uu_items = {it for _, it, _ in user_hist[uu]}
                        local_edge_count += len(recent_user_items_set.intersection(uu_items))

                possible_edges = max(1, len(recent_item_users_set) * max(1, len(recent_user_items_set)))
                density_proxy = local_edge_count / possible_edges

                business_burst_feats = self.recent_item_burst_features(
                    past_item_events=past_item_events,
                    user_hist=user_hist,
                    current_t=ts,
                )

                structural_feats = [
                    float(user_total),
                    float(user_recent),
                    float(user_since_last),
                    float(self.safe_mean(user_gaps)),
                    float(self.safe_std(user_gaps)),
                    float(user_recent / (user_total + 1e-6)),
                    float(sum(user_labels) / (user_total + 1e-6)),

                    float(item_total),
                    float(item_recent),
                    float(item_since_last),
                    float(item_recent / (item_total + 1e-6)),
                    float(sum(item_labels) / (item_total + 1e-6)),

                    float(pair_count),
                    float(pair_since_last),
                    float(sum(pair_labels) / (pair_count + 1e-6)),

                    float(self.safe_mean(local_user_side_ratios)),
                    float(self.safe_mean(local_item_side_ratios)),
                    float(density_proxy),
                ]

                structural_feats.extend(business_burst_feats)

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
                samples.append(sample)

            user_hist[u].append((ts, i, label))
            item_hist[i].append((ts, u, label))
            pair_hist[(u, i)].append((ts, label))

        train_samples, val_samples, test_samples = self.split_by_time(samples)

        train_labels = [s["label"] for s in train_samples]
        val_labels = [s["label"] for s in val_samples]
        test_labels = [s["label"] for s in test_samples]

        metadata = {
            "num_rows": len(df),
            "num_samples": len(samples),
            "num_users": int(df["u"].nunique()),
            "num_items": int(df["i"].nunique()),
            "max_user_id": int(df["u"].max()),
            "max_item_id": int(df["i"].max()),
            "history_len": self.history_len,
            "user_neighbor_len": self.user_neighbor_len,
            "item_neighbor_len": self.item_neighbor_len,
            "friend_len": 10,
            "friend_item_len": 10,
            "num_structural_feats": 26,
            "num_train": len(train_samples),
            "num_val": len(val_samples),
            "num_test": len(test_samples),
            "train_pos": int(sum(train_labels)),
            "train_neg": int(len(train_labels) - sum(train_labels)),
            "val_pos": int(sum(val_labels)),
            "val_neg": int(len(val_labels) - sum(val_labels)),
            "test_pos": int(sum(test_labels)),
            "test_neg": int(len(test_labels) - sum(test_labels)),
            "num_pos": int(sum(train_labels)),
            "num_neg": int(len(train_labels) - sum(train_labels)),
            "recent_window_seconds": self.recent_window_seconds,
            "sampling": "all_edges_time_split",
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

    def recent_item_burst_features(self, past_item_events, user_hist, current_t):
        """
        Business-level fraud burst features.

        past_item_events:
            list of (ts, user, label) for the target business before current_t
        user_hist:
            dictionary user -> historical events
        """

        one_day = 1 * 24 * 3600
        seven_days = 7 * 24 * 3600
        thirty_days = 30 * 24 * 3600

        recent_1d = []
        recent_7d = []
        recent_30d = []

        for t, u, lab in past_item_events:
            dt = current_t - t

            if dt <= one_day:
                recent_1d.append((t, u, lab))

            if dt <= seven_days:
                recent_7d.append((t, u, lab))

            if dt <= thirty_days:
                recent_30d.append((t, u, lab))

        item_recent_1d = len(recent_1d)
        item_recent_7d = len(recent_7d)
        item_recent_30d = len(recent_30d)

        # Review velocity changes
        item_velocity_1d_7d = item_recent_1d / (item_recent_7d + 1e-6)
        item_velocity_7d_30d = item_recent_7d / (item_recent_30d + 1e-6)

        # Unique recent reviewers
        recent_users_30d = [u for _, u, _ in recent_30d]
        unique_recent_users_30d = len(set(recent_users_30d))

        # New-user ratio:
        # reviewers whose previous history is very small
        new_user_count = 0
        for u in set(recent_users_30d):
            if len(user_hist[u]) <= 1:
                new_user_count += 1

        item_new_user_ratio_30d = new_user_count / (unique_recent_users_30d + 1e-6)

        # Recent anomaly ratio around this business
        if item_recent_30d > 0:
            item_recent_anom_ratio_30d = sum(lab for _, _, lab in recent_30d) / item_recent_30d
        else:
            item_recent_anom_ratio_30d = 0.0

        return [
            float(item_recent_1d),
            float(item_recent_7d),
            float(item_recent_30d),
            float(item_velocity_1d_7d),
            float(item_velocity_7d_30d),
            float(unique_recent_users_30d),
            float(item_new_user_ratio_30d),
            float(item_recent_anom_ratio_30d),
        ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/formatted/ml_yelp.csv")
    parser.add_argument("--output", type=str, default="data/processed/hybrid_yelp.pkl")
    parser.add_argument("--history_len", type=int, default=20)
    parser.add_argument("--user_neighbor_len", type=int, default=10)
    parser.add_argument("--item_neighbor_len", type=int, default=10)
    parser.add_argument("--recent_window_days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    preprocessor = YelpPreprocessor(
        input_path=args.input,
        output_path=args.output,
        history_len=args.history_len,
        user_neighbor_len=args.user_neighbor_len,
        item_neighbor_len=args.item_neighbor_len,
        recent_window_seconds=args.recent_window_days * 24 * 3600,
        seed=args.seed,
    )
    preprocessor.run()


if __name__ == "__main__":
    main()