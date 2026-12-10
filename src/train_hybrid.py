from typing import Dict, Tuple, Any

import numpy as np
import torch
import torch.nn.functional as F

from src.metrics import compute_metrics, find_best_f1_threshold, format_metrics
from src.utils import move_batch_to_device, save_checkpoint

def behavior_structure_contrastive_loss(
    behavior_repr: torch.Tensor,
    structure_repr: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """
    InfoNCE contrastive loss between behavior and structure representations.

    Positive pair:
        behavior_repr[k] <-> structure_repr[k]

    Negative pairs:
        behavior_repr[k] <-> structure_repr[j], j != k
    """
    behavior_repr = F.normalize(behavior_repr, dim=-1)
    structure_repr = F.normalize(structure_repr, dim=-1)

    logits = behavior_repr @ structure_repr.T
    logits = logits / temperature

    labels = torch.arange(logits.size(0), device=logits.device)

    loss_b2s = F.cross_entropy(logits, labels)
    loss_s2b = F.cross_entropy(logits.T, labels)

    return 0.5 * (loss_b2s + loss_s2b)


def compute_total_loss(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    criterion: torch.nn.Module,
    contrastive_alpha: float = 0.0,
    contrastive_temperature: float = 0.2,
    contrastive_normal_only: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute total loss:
        BCEWithLogitsLoss + optional behavior-structure contrastive loss.

    Contrastive loss:
        If contrastive_normal_only=True, only normal samples are aligned.
        This follows the idea:
            normal interactions: behavior and structure should agree
            anomalies: behavior and structure may disagree
    """
    labels = batch["label"].float()

    if contrastive_alpha > 0:
        logits, aux = model(batch, return_aux=True)
    else:
        logits = model(batch, return_aux=False)
        aux = None

    bce_loss = criterion(logits, labels)
    total_loss = bce_loss

    if contrastive_alpha > 0 and aux is not None:
        if contrastive_normal_only:
            mask = labels == 0
        else:
            mask = torch.ones_like(labels, dtype=torch.bool)

        if mask.sum() > 1:
            cl_loss = behavior_structure_contrastive_loss(
                behavior_repr=aux["behavior_repr"][mask],
                structure_repr=aux["structure_repr"][mask],
                temperature=contrastive_temperature,
            )
            total_loss = bce_loss + contrastive_alpha * cl_loss

    return total_loss, logits


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
    grad_clip: float = None,
    contrastive_alpha: float = 0.0,
    contrastive_temperature: float = 0.2,
    contrastive_normal_only: bool = True,
) -> Dict[str, float]:
    """
    Train model for one epoch.
    """
    model.train()

    total_loss = 0.0
    all_probs = []
    all_labels = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        loss, logits = compute_total_loss(
            model=model,
            batch=batch,
            criterion=criterion,
            contrastive_alpha=contrastive_alpha,
            contrastive_temperature=contrastive_temperature,
            contrastive_normal_only=contrastive_normal_only,
        )

        optimizer.zero_grad()
        loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        labels = batch["label"].float()
        probs = torch.sigmoid(logits).detach().cpu().numpy()

        all_probs.append(probs)
        all_labels.append(labels.detach().cpu().numpy())

        total_loss += loss.item()

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    metrics = compute_metrics(all_labels, all_probs, threshold=0.5)
    metrics["loss"] = total_loss / max(1, len(loader))

    return metrics


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    threshold: float = 0.5,
    tune_threshold: bool = False,
) -> Tuple[Dict[str, float], float]:
    """
    Evaluate model.

    If tune_threshold=True:
        Select best F1 threshold on this split.
        This should be used on validation only.
    """
    model.eval()

    total_loss = 0.0
    all_probs = []
    all_labels = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        labels = batch["label"].float()
        logits = model(batch, return_aux=False)

        loss = criterion(logits, labels)
        probs = torch.sigmoid(logits).detach().cpu().numpy()

        all_probs.append(probs)
        all_labels.append(labels.detach().cpu().numpy())

        total_loss += loss.item()

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    if tune_threshold:
        threshold, _ = find_best_f1_threshold(all_labels, all_probs)

    metrics = compute_metrics(all_labels, all_probs, threshold=threshold)
    metrics["loss"] = total_loss / max(1, len(loader))

    return metrics, threshold


def train_model(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
    num_epochs: int = 20,
    grad_clip: float = None,
    early_stopping_patience: int = 5,
    checkpoint_path: str = None,
    monitor_metric: str = "auc",
    contrastive_alpha: float = 0.0,
    contrastive_temperature: float = 0.2,
    contrastive_normal_only: bool = True,
) -> Tuple[Dict[str, Any], float]:
    """
    Full training loop.

    Uses:
        - validation set for early stopping
        - validation set for threshold selection
        - test set only for final reporting
    """
    best_val_metric = -1.0
    best_threshold = 0.5
    best_epoch = -1
    patience_counter = 0

    history = {
        "train": [],
        "val": [],
        "test": None,
        "best_epoch": None,
        "best_threshold": None,
    }

    for epoch in range(num_epochs):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            grad_clip=grad_clip,
            contrastive_alpha=contrastive_alpha,
            contrastive_temperature=contrastive_temperature,
            contrastive_normal_only=contrastive_normal_only,
        )

        val_metrics, val_threshold = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=0.5,
            tune_threshold=True,
        )

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        print(f"Epoch {epoch}")
        print(format_metrics(train_metrics, prefix="  Train"))
        print(format_metrics(val_metrics, prefix="  Val"))
        print(f"  Val threshold={val_threshold:.4f}")

        current_val_metric = val_metrics.get(monitor_metric, None)
        if current_val_metric is None:
            raise ValueError(f"monitor_metric={monitor_metric} not found in validation metrics.")

        if current_val_metric > best_val_metric:
            best_val_metric = current_val_metric
            best_threshold = val_threshold
            best_epoch = epoch
            patience_counter = 0

            if checkpoint_path is not None:
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_metric=best_val_metric,
                    path=checkpoint_path,
                    extra={
                        "best_threshold": best_threshold,
                        "monitor_metric": monitor_metric,
                    },
                )
        else:
            patience_counter += 1

        if patience_counter >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    # Load best checkpoint before testing
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics, _ = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        threshold=best_threshold,
        tune_threshold=False,
    )

    history["test"] = test_metrics
    history["best_epoch"] = best_epoch
    history["best_threshold"] = best_threshold

    print("\nFinal Test Results")
    print(format_metrics(test_metrics, prefix="  Test"))
    print(f"  Best epoch={best_epoch}")
    print(f"  Test threshold={best_threshold:.4f}")

    return history, best_threshold