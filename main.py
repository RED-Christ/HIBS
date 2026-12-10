import os
import argparse
import pickle
import torch

from torch.utils.data import DataLoader

from src.utils import (
    set_seed,
    load_json,
    save_json,
    get_device,
    create_run_dir,
    count_parameters,
)
from src.dataset_hybrid import HybridDataset, hybrid_collate_fn
from src.model_hybrid import HybridAnomalyModel
from src.train_hybrid import train_model


CONFIG_MAP = {
    "mooc": "configs/mooc.json",
    "yelp": "configs/yelp.json",
    "digg_1": "configs/digg_1.json",
    "digg_5": "configs/digg_5.json",
    "digg_10": "configs/digg_10.json",
}


def load_metadata(data_path: str):
    with open(data_path, "rb") as f:
        obj = pickle.load(f)
    return obj["metadata"]


def build_dataloaders(config):
    train_ds = HybridDataset(config["data_path"], split="train")
    val_ds = HybridDataset(config["data_path"], split="val")
    test_ds = HybridDataset(config["data_path"], split="test")

    train_loader = DataLoader(
        train_ds,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        collate_fn=hybrid_collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        collate_fn=hybrid_collate_fn,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        collate_fn=hybrid_collate_fn,
    )

    return train_ds, val_ds, test_ds, train_loader, val_loader, test_loader


def build_criterion(config, metadata, device):
    if config.get("use_pos_weight", False):
        num_pos = metadata.get("num_pos", None)
        num_neg = metadata.get("num_neg", None)

        if num_pos is None or num_neg is None or num_pos == 0:
            print("Warning: pos_weight requested but num_pos/num_neg invalid. Using normal BCE.")
            return torch.nn.BCEWithLogitsLoss()

        pos_weight_value = num_neg / (num_pos + 1e-6)

        # Avoid extremely large weights if a dataset is severely imbalanced.
        max_pos_weight = config.get("max_pos_weight", None)
        if max_pos_weight is not None:
            pos_weight_value = min(float(pos_weight_value), float(max_pos_weight))

        pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32).to(device)
        print(f"Using pos_weight={pos_weight_value:.4f}")

        return torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    return torch.nn.BCEWithLogitsLoss()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=list(CONFIG_MAP.keys()),
        help="Dataset name: mooc, yelp, digg_1, digg_5, digg_10",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional custom config path. If not provided, uses configs/<dataset>.json",
    )
    args = parser.parse_args()

    config_path = args.config if args.config is not None else CONFIG_MAP[args.dataset]
    config = load_json(config_path)

    set_seed(config.get("seed", 42))
    device = get_device()

    print("=" * 80)
    print(f"Dataset: {config['dataset_name']}")
    print(f"Config:  {config_path}")
    print(f"Device:  {device}")
    print("=" * 80)

    metadata = load_metadata(config["data_path"])

    print("Metadata:")
    for k, v in metadata.items():
        print(f"  {k}: {v}")

    train_ds, val_ds, test_ds, train_loader, val_loader, test_loader = build_dataloaders(config)

    print("\nDataset sizes:")
    print(f"  Train: {len(train_ds)}")
    print(f"  Val:   {len(val_ds)}")
    print(f"  Test:  {len(test_ds)}")

    num_users = metadata["max_user_id"] + 1
    num_items = metadata["max_item_id"] + 1
    structural_feat_dim = metadata["num_structural_feats"]

    model = HybridAnomalyModel(
        num_users=num_users,
        num_items=num_items,
        structural_feat_dim=structural_feat_dim,
        hidden_dim=config["hidden_dim"],
        user_emb_dim=config["user_emb_dim"],
        item_emb_dim=config["item_emb_dim"],
        time_dim=config["time_dim"],
        dropout=config["dropout"],
        padding_idx=0,
    ).to(device)

    print(f"\nTrainable parameters: {count_parameters(model):,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    criterion = build_criterion(config, metadata, device)

    run_dir = create_run_dir(
        base_dir=config["results_dir"],
        dataset_name=config["dataset_name"],
    )

    checkpoint_dir = os.path.join(config["checkpoint_dir"], config["dataset_name"])
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_path = os.path.join(checkpoint_dir, "best_model.pt")

    save_json(config, os.path.join(run_dir, "config.json"))
    save_json(metadata, os.path.join(run_dir, "metadata.json"))

    history, best_threshold = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        num_epochs=config["num_epochs"],
        grad_clip=config["grad_clip"],
        early_stopping_patience=config["early_stopping_patience"],
        checkpoint_path=checkpoint_path,
        monitor_metric=config.get("monitor_metric", "auc"),
        contrastive_alpha=config.get("contrastive_alpha", 0.0),
        contrastive_temperature=config.get("contrastive_temperature", 0.2),
        contrastive_normal_only=config.get("contrastive_normal_only", True),
    )

    results = {
        "dataset": config["dataset_name"],
        "best_threshold": best_threshold,
        "best_epoch": history["best_epoch"],
        "test_metrics": history["test"],
        "train_history": history["train"],
        "val_history": history["val"],
        "checkpoint_path": checkpoint_path,
    }

    save_json(results, os.path.join(run_dir, "results.json"))

    print("\nSaved results to:")
    print(f"  {run_dir}")
    print(f"Saved checkpoint to:")
    print(f"  {checkpoint_path}")

if __name__ == "__main__":
    main()