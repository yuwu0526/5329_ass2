# ============================================================
# Feature Extraction Utilities
# ============================================================

import os
import torch

from masks.random_mask import random_masking
from masks.block_mask import block_masking
from masks.edge_mask import edge_masking
from masks.structure_mask import structure_masking

from utils.visualization_utils import (
    patchify,
    apply_mask_to_image,
)


def extract_encoder_features(
    encoder,
    dataloader,
    device,
    mask_strategy="random",
    mask_ratio=0.75,
    patch_size=16,
    image_size=224,
    max_batches=None,
):
    """
    Extract encoder features under a given masking strategy.

    Args:
        encoder: ViT encoder model.
        dataloader: image dataloader.
        device: cpu or cuda.
        mask_strategy: random / block / edge / structure.
        mask_ratio: masking ratio.
        patch_size: patch size.
        image_size: input image size.
        max_batches: optional batch limit for quick experiments.

    Returns:
        all_features: [num_samples, feature_dim]
        all_labels: [num_samples]
    """

    encoder.eval()

    all_features = []
    all_labels = []

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            images = images.to(device)
            labels = labels.to(device)

            patches = patchify(images, patch_size)

            if mask_strategy == "random":
                _, mask, _ = random_masking(
                    patches,
                    mask_ratio=mask_ratio,
                )

            elif mask_strategy == "block":
                _, mask, _ = block_masking(
                    patches,
                    mask_ratio=mask_ratio,
                    grid_size=image_size // patch_size,
                    block_size=4,
                )

            elif mask_strategy == "edge":
                _, mask, _ = edge_masking(
                    images,
                    patches,
                    mask_ratio=mask_ratio,
                    patch_size=patch_size,
                )

            elif mask_strategy == "structure":
                _, mask, _ = structure_masking(
                    images,
                    patches,
                    mask_ratio=mask_ratio,
                    patch_size=patch_size,
                )

            else:
                raise ValueError(f"Unknown mask strategy: {mask_strategy}")

            masked_images = apply_mask_to_image(
                patches,
                mask,
                patch_size=patch_size,
                img_size=image_size,
            )

            features = encoder(masked_images)

            all_features.append(features.cpu())
            all_labels.append(labels.cpu())

            if max_batches is not None and batch_idx + 1 >= max_batches:
                break

    all_features = torch.cat(all_features, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    return all_features, all_labels


def save_features(features, labels, save_path):
    """
    Save extracted features and labels.
    """

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    torch.save(
        {
            "features": features,
            "labels": labels,
        },
        save_path,
    )

    print(f"Saved features to {save_path}")