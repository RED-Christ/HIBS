import pickle
from typing import Dict, List, Any

import torch
from torch.utils.data import Dataset


class HybridDataset(Dataset):
    """
    Dataset for processed hybrid anomaly detection samples.

    Expected processed file format:
    {
        "train": [sample_dict, ...],
        "val": [sample_dict, ...],
        "test": [sample_dict, ...],
        "metadata": {...}
    }

    Each sample contains:
        - source-side behavior:
            history_items, history_gaps

        - destination-side behavior:
            history_users, history_user_gaps

        - local structure:
            user_neighbor_items, item_neighbor_users

        - optional heterogeneous social context:
            friend_users, friend_recent_items

        - structural features:
            structural_feats

        - label:
            1 = anomaly, 0 = normal
    """

    def __init__(self, data_path: str, split: str = "train"):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be one of ['train', 'val', 'test'], got: {split}")

        with open(data_path, "rb") as f:
            obj = pickle.load(f)

        self.samples = obj[split]
        self.metadata = obj.get("metadata", {})
        self.split = split

        self.history_len = int(self.metadata.get("history_len", 20))
        self.user_neighbor_len = int(self.metadata.get("user_neighbor_len", 10))
        self.item_neighbor_len = int(self.metadata.get("item_neighbor_len", 10))
        self.friend_len = int(self.metadata.get("friend_len", 10))
        self.friend_item_len = int(self.metadata.get("friend_item_len", 10))
        self.num_structural_feats = int(self.metadata.get("num_structural_feats", 0))

    def __len__(self) -> int:
        return len(self.samples)

    def _get_list(self, sample: Dict[str, Any], key: str, length: int, pad_value: int = 0):
        """
        Safely get a fixed-length list from sample.
        If the key is missing, return a padded zero list.
        """
        value = sample.get(key, None)

        if value is None:
            return [pad_value] * length

        if len(value) != length:
            if len(value) > length:
                return list(value[-length:])
            return [pad_value] * (length - len(value)) + list(value)

        return value

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]

        history_items = torch.tensor(
            self._get_list(s, "history_items", self.history_len, 0),
            dtype=torch.long,
        )

        history_ts = torch.tensor(
            self._get_list(s, "history_ts", self.history_len, 0),
            dtype=torch.float32,
        )

        history_gaps = torch.tensor(
            self._get_list(s, "history_gaps", self.history_len, 0),
            dtype=torch.float32,
        )

        history_users = torch.tensor(
            self._get_list(s, "history_users", self.history_len, 0),
            dtype=torch.long,
        )

        history_user_gaps = torch.tensor(
            self._get_list(s, "history_user_gaps", self.history_len, 0),
            dtype=torch.float32,
        )

        user_neighbor_items = torch.tensor(
            self._get_list(s, "user_neighbor_items", self.user_neighbor_len, 0),
            dtype=torch.long,
        )

        item_neighbor_users = torch.tensor(
            self._get_list(s, "item_neighbor_users", self.item_neighbor_len, 0),
            dtype=torch.long,
        )

        friend_users = torch.tensor(
            self._get_list(s, "friend_users", self.friend_len, 0),
            dtype=torch.long,
        )

        friend_recent_items = torch.tensor(
            self._get_list(s, "friend_recent_items", self.friend_item_len, 0),
            dtype=torch.long,
        )

        structural_feats = torch.tensor(
            s["structural_feats"],
            dtype=torch.float32,
        )

        label = torch.tensor(float(s["label"]), dtype=torch.float32)

        user_id = torch.tensor(int(s["user_id"]), dtype=torch.long)
        target_item = torch.tensor(int(s["target_item"]), dtype=torch.long)
        target_ts = torch.tensor(float(s["target_ts"]), dtype=torch.float32)
        target_edge_idx = torch.tensor(int(s["target_edge_idx"]), dtype=torch.long)

        return {
            "user_id": user_id,
            "target_item": target_item,
            "target_ts": target_ts,
            "target_edge_idx": target_edge_idx,
            "label": label,

            # source-side behavior
            "history_items": history_items,
            "history_ts": history_ts,
            "history_gaps": history_gaps,

            # destination-side behavior
            "history_users": history_users,
            "history_user_gaps": history_user_gaps,

            # local bipartite structure
            "user_neighbor_items": user_neighbor_items,
            "item_neighbor_users": item_neighbor_users,

            # heterogeneous social context
            "friend_users": friend_users,
            "friend_recent_items": friend_recent_items,

            # structural statistics
            "structural_feats": structural_feats,
        }


def hybrid_collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate fixed-length samples into a batch dictionary.

    Since preprocessing already pads/trims sequences, we simply stack tensors.
    """
    if len(batch) == 0:
        raise ValueError("Empty batch received in hybrid_collate_fn.")

    output = {}

    for key in batch[0].keys():
        output[key] = torch.stack([sample[key] for sample in batch], dim=0)

    return output