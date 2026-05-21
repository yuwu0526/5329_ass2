# ============================================================
# Train MAE with Custom Masking Strategies
# ============================================================

import os
import sys
import csv
import numpy as np
from utils.dataset_utils import build_dataset

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

# Compatibility patch for old MAE positional embedding code.
np.float = float

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.experiment_config import (
    DATA_ROOT,
    IMAGE_SIZE,
    BATCH_SIZE,
    LEARNING_RATE,
    EPOCHS,
    CHECKPOINT_DIR,
    DATASET_NAME,
)

from models.models_mae import mae_vit_base_patch16, mae_vit_base_patch8


MAX_BATCHES = 200

def build_mae_model(patch_size=16):
    if patch_size == 16:
        return mae_vit_base_patch16()
    elif patch_size == 8:
        return mae_vit_base_patch8()
    else:
        raise ValueError(f"Unsupported patch size: {patch_size}")

def train_one_strategy(
    mask_strategy="random",
    mask_ratio=0.75,
    dataset_name=None,
    patch_size=16,
):
    if dataset_name is None:
        dataset_name = DATASET_NAME
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Mask strategy:", mask_strategy)
    print("Mask ratio:", mask_ratio)
    print("Dataset:", dataset_name)

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    trainset = build_dataset(
        dataset_name=dataset_name,
        data_root=DATA_ROOT,
        train=True,
        image_size=IMAGE_SIZE,
    )

    trainloader = DataLoader(
        trainset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
    )

    model = build_mae_model(patch_size=patch_size).to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.05,
    )

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    log_path = f"logs/mae_{dataset_name}_patch{patch_size}_{mask_strategy}_ratio_{mask_ratio}.csv"

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "avg_loss",
            "best_loss",
            "is_best",
            "num_batches",
        ])

    best_loss = float("inf")

    for epoch in range(EPOCHS):
        total_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(
            trainloader,
            desc=f"{mask_strategy} | ratio {mask_ratio} | epoch {epoch + 1}/{EPOCHS}"
        )

        for images, labels in progress_bar:
            if num_batches >= MAX_BATCHES:
                break

            images = images.to(device)

            loss, pred, mask = model(
                images,
                mask_ratio=mask_ratio,
                mask_strategy=mask_strategy,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            progress_bar.set_postfix({
                "batch": num_batches,
                "loss": f"{loss.item():.6f}",
                "avg_loss": f"{total_loss / num_batches:.6f}",
            })

        avg_loss = total_loss / num_batches
        is_best = avg_loss < best_loss

                # ============================================================
        # Save checkpoint for every epoch
        # ============================================================

        epoch_checkpoint_dir = (
            f"{CHECKPOINT_DIR}/all_epochs/"
            f"{dataset_name}_patch{patch_size}/"
            f"{mask_strategy}_ratio_{mask_ratio}"
        )

        os.makedirs(epoch_checkpoint_dir, exist_ok=True)

        epoch_checkpoint_path = (
            f"{epoch_checkpoint_dir}/"
            f"mae_{dataset_name}_patch{patch_size}_"
            f"{mask_strategy}_ratio_{mask_ratio}_"
            f"epoch_{epoch + 1:03d}.pth"
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "mask_strategy": mask_strategy,
                "mask_ratio": mask_ratio,
                "epoch": epoch + 1,
                "avg_loss": avg_loss,
                "best_loss": best_loss,
                "num_batches": num_batches,
            },
            epoch_checkpoint_path,
        )

        if is_best:
            best_loss = avg_loss

            best_checkpoint_path = (
                f"{CHECKPOINT_DIR}/best_mae_{dataset_name}_patch{patch_size}_{mask_strategy}_ratio_{mask_ratio}.pth"
            )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "mask_strategy": mask_strategy,
                    "mask_ratio": mask_ratio,
                    "epoch": epoch + 1,
                    "best_loss": best_loss,
                    "num_batches": num_batches,
                },
                best_checkpoint_path,
            )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Strategy: {mask_strategy} "
            f"Ratio: {mask_ratio} "
            f"Loss: {avg_loss:.6f} "
            f"Best: {best_loss:.6f}"
        )

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,
                avg_loss,
                best_loss,
                is_best,
                num_batches,
            ])

    print(f"Saved best checkpoint to {best_checkpoint_path}")
    print(f"Saved loss log to {log_path}")

    return {
        "mask_strategy": mask_strategy,
        "mask_ratio": mask_ratio,
        "best_loss": best_loss,
        "log_path": log_path,
        "best_checkpoint_path": best_checkpoint_path,
    }

def run_experiments(
    strategies=None,
    ratios=None,
    dataset_name=None,
    patch_size=16,
):
    """
    Run multiple MAE experiments.

    Returns:
        results: list of dictionaries containing experiment results.
    """
    if strategies is None:
        strategies = [
            "random",
            "block",
            "edge",
            "structure",
        ]

    if ratios is None:
        ratios = [
            0.5,
            0.75,
            0.9,
        ]

    results = []

    for strategy in strategies:
        for ratio in ratios:
            result = train_one_strategy(
                mask_strategy=strategy,
                mask_ratio=ratio,
                dataset_name=dataset_name,
                patch_size=patch_size,
            )
            results.append(result)

    return results


if __name__ == "__main__":
    run_experiments()
