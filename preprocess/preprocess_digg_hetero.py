import os
import json
import pickle
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm


class DiggHeteroPreprocessor:
    """
    Digg heterogeneous preprocessing.

    Inputs:
        votes CSV:
            u, i, idx, label, ts

        friends CSV:
            u, friend, ts, mutual

    Output sample contains:
        - source-side behavior: history_items, history_gaps
        - destination-side behavior: history_users, history_user_gaps
        - bipartite local structure: user_neighbor_items, item_neighbor_users
        - social structure: friend_users, friend_recent_items
        - structural_feats including vote + friend context
    """

    def __init__(
        self,
        votes_path,
        friends_path,
        output_path,
        history_len=20,
        user_neighbor_len=10,
        item_neighbor_len=10,
        friend_len=10,
        friend_item_len=10,
        recent_window_seconds=7 * 24 * 3600,
        train_ratio=0.6,
        val_ratio=0.2,
        min_user_history=1,
        min_item_history=1,
        seed=42,
    ):
        self.votes_path = votes_path
        self.friends_path = friends_path
        self.output_path = output_path

        self.history_len = history_len
        self.user_neighbor_len = user_neighbor_len
        self.item_neighbor_len = item_neighbor_len
        self.friend_len = friend_len
        self.friend_item_len = friend_item_len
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

    def load_votes(self):
        df = pd.read_csv(self.votes_path)

        required = {"u", "i", "idx", "label", "ts"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Votes file missing columns: {missing}")

        df = df.sort_values(["ts", "idx"]).reset_index(drop=True)

        df["u"] = df["u"].astype(int)
        df["i"] = df["i"].astype(int)
        df["idx"] = df["idx"].astype(int)
        df["label"] = df["label"].astype(int)
        df["ts"] = df["ts"].astype(float)

        return df

    def load_friends(self):
        df = pd.read_csv(self.friends_path)

        required = {"u", "friend", "ts", "mutual"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Friends file missing columns: {missing}")

        df = df.sort_values(["ts"]).reset_index(drop=True)

        df["u"] = df["u"].astype(int)
        df["friend"] = df["friend"].astype(int)
        df["ts"] = df["ts"].astype(float)
        df["mutual"] = df["mutual"].astype(int)

        return df

    def build_friend_history_index(self, friends_df):
        """
        Build static-ish friend history index:
            user -> [(friend, ts, mutual)]

        We will only use friends whose friend_date < target time.
        """
        user_to_friends = defaultdict(list)

        for _, row in tqdm(friends_df.iterrows(), total=len(friends_df), desc="Index friends"):
            u = int(row["u"])
            f = int(row["friend"])
            ts = float(row["ts"])
            mutual = int(row["mutual"])

            user_to_friends[u].append((f, ts, mutual))

            # If mutual == 1, add reverse direction too.
            # If mutual == 0, keep only directed edge u -> f.
            if mutual == 1:
                user_to_friends[f].append((u, ts, mutual))

        for u in user_to_friends:
            user_to_friends[u].sort(key=lambda x: x[1])

        return user_to_friends

    def get_active_friends(self, user_to_friends, u, current_t):
        """
        Return friends of u whose friendship timestamp is before current_t.
        """
        friends = user_to_friends.get(u, [])
        active = [f for f, ts, _ in friends if ts < current_t]
        return active

    def split_by_time(self, samples):
        samples = sorted(samples, key=lambda x: x["target_ts"])

        n = len(samples)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)

        train = samples[:n_train]
        val = samples[n_train:n_train + n_val]
        test = samples[n_train + n_val:]

        return train, val, test

    def build_samples(self):
        votes_df = self.load_votes()
        friends_df = self.load_friends()
        user_to_friends = self.build_friend_history_index(friends_df)

        user_hist = defaultdict(list)      # u -> [(ts, item, label)]
        item_hist = defaultdict(list)      # i -> [(ts, user, label)]
        pair_hist = defaultdict(list)      # (u, i) -> [(ts, label)]

        samples = []

        for _, row in tqdm(votes_df.iterrows(), total=len(votes_df), desc="Build Digg hetero samples"):
            u = int(row["u"])
            i = int(row["i"])
            label = int(row["label"])
            ts = float(row["ts"])
            edge_idx = int(row["idx"])

            past_user_events = user_hist[u]
            past_item_events = item_hist[i]
            past_pair_events = pair_hist[(u, i)]

            if (
                len(past_user_events) >= self.min_user_history
                and len(past_item_events) >= self.min_item_history
            ):
                # ======================================================
                # 1) Source-side behavior: user -> past voted stories
                # ======================================================
                hist_items = [it for _, it, _ in past_user_events]
                hist_ts = [t for t, _, _ in past_user_events]

                hist_items = self.pad_or_trim(hist_items, self.history_len, 0)
                hist_ts = self.pad_or_trim(hist_ts, self.history_len, 0.0)

                hist_gaps = self.compute_time_gaps(hist_ts)
                hist_gaps = self.pad_or_trim(hist_gaps, self.history_len, 0.0)

                # ======================================================
                # 2) Destination-side behavior: story <- past voters
                # ======================================================
                hist_users = [uu for _, uu, _ in past_item_events]
                hist_users_ts = [t for t, _, _ in past_item_events]

                hist_users = self.pad_or_trim(hist_users, self.history_len, 0)
                hist_users_ts = self.pad_or_trim(hist_users_ts, self.history_len, 0.0)

                hist_user_gaps = self.compute_time_gaps(hist_users_ts)
                hist_user_gaps = self.pad_or_trim(hist_user_gaps, self.history_len, 0.0)

                # ======================================================
                # 3) Bipartite local structure
                # ======================================================
                user_neighbor_items = [it for _, it, _ in past_user_events]
                user_neighbor_items = self.pad_or_trim(
                    user_neighbor_items,
                    self.user_neighbor_len,
                    0,
                )

                item_neighbor_users = [uu for _, uu, _ in past_item_events]
                item_neighbor_users = self.pad_or_trim(
                    item_neighbor_users,
                    self.item_neighbor_len,
                    0,
                )

                user_times = [t for t, _, _ in past_user_events]
                user_labels = [lab for _, _, lab in past_user_events]

                item_times = [t for t, _, _ in past_item_events]
                item_labels = [lab for _, _, lab in past_item_events]

                pair_times = [t for t, _ in past_pair_events]
                pair_labels = [lab for _, lab in past_pair_events]

                user_total_votes = len(past_user_events)
                user_recent_votes = self.count_recent_times(user_times, ts)
                user_time_since_last = ts - user_times[-1] if user_times else 0.0

                recent_user_times = user_times[-self.history_len:]
                user_gaps = np.diff(recent_user_times) if len(recent_user_times) > 1 else np.array([])
                user_gap_mean = self.safe_mean(user_gaps)
                user_gap_std = self.safe_std(user_gaps)

                user_burst_ratio = user_recent_votes / (user_total_votes + 1e-6)
                user_anom_ratio = sum(user_labels) / (user_total_votes + 1e-6)

                item_total_votes = len(past_item_events)
                item_recent_votes = self.count_recent_times(item_times, ts)
                item_time_since_last = ts - item_times[-1] if item_times else 0.0

                item_burst_ratio = item_recent_votes / (item_total_votes + 1e-6)
                item_anom_ratio = sum(item_labels) / (item_total_votes + 1e-6)

                pair_count = len(past_pair_events)
                pair_time_since_last = ts - pair_times[-1] if pair_times else 0.0
                pair_anom_ratio = sum(pair_labels) / (pair_count + 1e-6)

                # ======================================================
                # 4) Friend/social heterogeneous context
                # ======================================================
                active_friends = self.get_active_friends(user_to_friends, u, ts)
                active_friends_set = set(active_friends)

                # Recent/padded friend users for model input
                friend_users = self.pad_or_trim(active_friends, self.friend_len, 0)

                # Voters of target story before current time
                past_story_voters = {uu for _, uu, _ in past_item_events}

                # Friends of u who already voted target story
                friend_story_overlap = active_friends_set.intersection(past_story_voters)
                friend_overlap_count = len(friend_story_overlap)
                friend_overlap_ratio = friend_overlap_count / (len(active_friends_set) + 1e-6)

                # Activity and anomaly statistics of friends
                friend_total_votes = 0
                friend_recent_votes = 0
                friend_anom_votes = 0

                friend_recent_items_all = []
                friend_vote_counts = []

                for f in active_friends:
                    f_events = user_hist[f]
                    f_times = [tt for tt, _, _ in f_events]
                    f_labels = [lab for _, _, lab in f_events]
                    f_items = [it for _, it, _ in f_events]

                    friend_total_votes += len(f_events)
                    friend_recent_votes += self.count_recent_times(f_times, ts)
                    friend_anom_votes += sum(f_labels)
                    friend_vote_counts.append(len(f_events))

                    # collect recent voted stories by friends
                    friend_recent_items_all.extend(f_items[-self.friend_item_len:])

                friend_activity_ratio = friend_recent_votes / (friend_total_votes + 1e-6)
                friend_anom_ratio = friend_anom_votes / (friend_total_votes + 1e-6)
                friend_avg_vote_count = self.safe_mean(friend_vote_counts)
                friend_vote_count_std = self.safe_std(friend_vote_counts)

                friend_recent_items = self.pad_or_trim(
                    friend_recent_items_all,
                    self.friend_item_len,
                    0,
                )

                # Co-voting density proxy:
                # among active friends, how much do they vote for user's recent stories?
                recent_user_items = set([x for x in user_neighbor_items if x != 0])
                friend_covote_count = 0

                if active_friends_set and recent_user_items:
                    for f in active_friends_set:
                        f_items = {it for _, it, _ in user_hist[f]}
                        friend_covote_count += len(f_items.intersection(recent_user_items))

                friend_covote_density = friend_covote_count / (
                    len(active_friends_set) * max(1, len(recent_user_items)) + 1e-6
                )

                # Existing bipartite density proxy
                recent_item_users = set([x for x in item_neighbor_users if x != 0])

                local_edge_count = 0
                if recent_user_items and recent_item_users:
                    for uu in recent_item_users:
                        uu_items = {it for _, it, _ in user_hist[uu]}
                        local_edge_count += len(recent_user_items.intersection(uu_items))

                possible_edges = max(
                    1,
                    len(recent_item_users) * max(1, len(recent_user_items)),
                )
                density_proxy = local_edge_count / possible_edges

                # ======================================================
                # 5) Final heterogeneous structural features
                # ======================================================
                structural_feats = [
                    # user vote behavior statistics
                    float(user_total_votes),
                    float(user_recent_votes),
                    float(user_time_since_last),
                    float(user_gap_mean),
                    float(user_gap_std),
                    float(user_burst_ratio),
                    float(user_anom_ratio),

                    # story receiving statistics
                    float(item_total_votes),
                    float(item_recent_votes),
                    float(item_time_since_last),
                    float(item_burst_ratio),
                    float(item_anom_ratio),

                    # pair statistics
                    float(pair_count),
                    float(pair_time_since_last),
                    float(pair_anom_ratio),

                    # bipartite local density
                    float(density_proxy),

                    # social / friend heterogeneous statistics
                    float(len(active_friends_set)),
                    float(friend_overlap_count),
                    float(friend_overlap_ratio),
                    float(friend_total_votes),
                    float(friend_recent_votes),
                    float(friend_activity_ratio),
                    float(friend_anom_ratio),
                    float(friend_avg_vote_count),
                    float(friend_vote_count_std),
                    float(friend_covote_density),
                ]

                sample = {
                    "user_id": u,
                    "target_item": i,
                    "target_ts": ts,
                    "target_edge_idx": edge_idx,
                    "label": label,

                    # source-side behavior
                    "history_items": hist_items,
                    "history_ts": hist_ts,
                    "history_gaps": hist_gaps,

                    # destination-side behavior
                    "history_users": hist_users,
                    "history_users_ts": hist_users_ts,
                    "history_user_gaps": hist_user_gaps,

                    # bipartite local structure
                    "user_neighbor_items": user_neighbor_items,
                    "item_neighbor_users": item_neighbor_users,

                    # heterogeneous social context
                    "friend_users": friend_users,
                    "friend_recent_items": friend_recent_items,

                    # structural statistics
                    "structural_feats": structural_feats,
                }

                samples.append(sample)

            # Update vote histories AFTER sample creation: no leakage.
            user_hist[u].append((ts, i, label))
            item_hist[i].append((ts, u, label))
            pair_hist[(u, i)].append((ts, label))

        train_samples, val_samples, test_samples = self.split_by_time(samples)

        train_labels = [s["label"] for s in train_samples]
        val_labels = [s["label"] for s in val_samples]
        test_labels = [s["label"] for s in test_samples]

        metadata = {
            "num_rows": len(votes_df),
            "num_samples": len(samples),
            "num_users": int(votes_df["u"].nunique()),
            "num_items": int(votes_df["i"].nunique()),
            "max_user_id": int(max(votes_df["u"].max(), friends_df["u"].max(), friends_df["friend"].max())),
            "max_item_id": int(votes_df["i"].max()),

            "history_len": self.history_len,
            "user_neighbor_len": self.user_neighbor_len,
            "item_neighbor_len": self.item_neighbor_len,
            "friend_len": self.friend_len,
            "friend_item_len": self.friend_item_len,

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

            # compatibility with main_hybrid.py
            "num_pos": int(sum(train_labels)),
            "num_neg": int(len(train_labels) - sum(train_labels)),

            "recent_window_seconds": self.recent_window_seconds,
            "sampling": "all_edges_time_split_with_friend_context",
            "seed": self.seed,
        }

        return {
            "train": train_samples,
            "val": val_samples,
            "test": test_samples,
            "metadata": metadata,
        }

    def save(self, obj):
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)

        with open(self.output_path, "wb") as f:
            pickle.dump(obj, f)

        meta_path = os.path.splitext(self.output_path)[0] + "_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(obj["metadata"], f, indent=2)

    def run(self):
        obj = self.build_samples()
        self.save(obj)

        print("Saved:", self.output_path)
        print(json.dumps(obj["metadata"], indent=2))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--votes_path", type=str, default="data/formatted/ml_digg_5.csv")
    parser.add_argument("--friends_path", type=str, default="data/formatted/digg_friends_clean.csv")
    parser.add_argument("--output_path", type=str, default="data/processed/hybrid_digg_5.pkl")

    parser.add_argument("--history_len", type=int, default=20)
    parser.add_argument("--user_neighbor_len", type=int, default=10)
    parser.add_argument("--item_neighbor_len", type=int, default=10)
    parser.add_argument("--friend_len", type=int, default=10)
    parser.add_argument("--friend_item_len", type=int, default=10)

    parser.add_argument("--recent_window_days", type=int, default=7)
    parser.add_argument("--train_ratio", type=float, default=0.6)
    parser.add_argument("--val_ratio", type=float, default=0.2)

    parser.add_argument("--min_user_history", type=int, default=1)
    parser.add_argument("--min_item_history", type=int, default=1)

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    preprocessor = DiggHeteroPreprocessor(
        votes_path=args.votes_path,
        friends_path=args.friends_path,
        output_path=args.output_path,
        history_len=args.history_len,
        user_neighbor_len=args.user_neighbor_len,
        item_neighbor_len=args.item_neighbor_len,
        friend_len=args.friend_len,
        friend_item_len=args.friend_item_len,
        recent_window_seconds=args.recent_window_days * 24 * 3600,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        min_user_history=args.min_user_history,
        min_item_history=args.min_item_history,
        seed=args.seed,
    )

    preprocessor.run()


if __name__ == "__main__":
    main()