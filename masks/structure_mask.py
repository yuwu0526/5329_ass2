# ============================================================
# Structure-Prioritized Patch Masking
# This file implements structure-prioritized masking.
#
# Structure score combines:
#   1. edge strength
#   2. local intensity contrast
#
# Patches with stronger structural cues are masked first.
#
# Mask convention:
#   0 = visible patch
#   1 = masked patch
# ============================================================

import torch
import torch.nn.functional as F


def compute_structure_scores(images, patch_size=16):
    """
    Compute structure score for each patch.

    Args:
        images: Tensor of shape [B, 3, H, W]
            Input images.
        patch_size: int
            Patch size.

    Returns:
        structure_scores: Tensor of shape [B, N]
            Structure score for each patch.
    """

    B, C, H, W = images.shape

    # Convert images to grayscale.
    gray = images.mean(dim=1, keepdim=True)

    # Sobel kernels for edge strength.
    sobel_x = torch.tensor(
        [[-1, 0, 1],
         [-2, 0, 2],
         [-1, 0, 1]],
        dtype=images.dtype,
        device=images.device,
    ).view(1, 1, 3, 3)

    sobel_y = torch.tensor(
        [[-1, -2, -1],
         [0, 0, 0],
         [1, 2, 1]],
        dtype=images.dtype,
        device=images.device,
    ).view(1, 1, 3, 3)

    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)

    edge_strength = torch.sqrt(grad_x ** 2 + grad_y ** 2)

    h = H // patch_size
    w = W // patch_size

    # Compute patch-level edge scores.
    edge_patches = edge_strength.reshape(
        B,
        1,
        h,
        patch_size,
        w,
        patch_size
    )

    edge_patches = edge_patches.permute(0, 2, 4, 3, 5, 1)

    edge_scores = edge_patches.reshape(
        B,
        h * w,
        patch_size * patch_size
    ).mean(dim=-1)

    # Compute patch-level intensity contrast.
    gray_patches = gray.reshape(
        B,
        1,
        h,
        patch_size,
        w,
        patch_size
    )

    gray_patches = gray_patches.permute(0, 2, 4, 3, 5, 1)

    gray_patches = gray_patches.reshape(
        B,
        h * w,
        patch_size * patch_size
    )

    contrast_scores = gray_patches.std(dim=-1)

    # Combined structure score.
    structure_scores = edge_scores + contrast_scores

    return structure_scores


def structure_masking(images, patches, mask_ratio=0.75, patch_size=16):
    """
    Mask patches with high structure scores first.

    Args:
        images: Tensor of shape [B, 3, H, W]
            Original images.
        patches: Tensor of shape [B, N, D]
            Patch tokens.
        mask_ratio: float
            Proportion of patches to mask.
        patch_size: int
            Patch size.

    Returns:
        visible_patches: Tensor of shape [B, N_visible, D]
        mask: Tensor of shape [B, N]
            0 = visible, 1 = masked.
        ids_restore: Tensor of shape [B, N]
    """

    B, N, D = patches.shape
    num_mask = int(N * mask_ratio)

    # Compute patch-level structure scores.
    structure_scores = compute_structure_scores(
        images,
        patch_size=patch_size
    )

    # Higher structure score means the patch is masked first.
    ids_sorted = torch.argsort(
        structure_scores,
        dim=1,
        descending=True
    )

    ids_mask = ids_sorted[:, :num_mask]
    ids_keep = ids_sorted[:, num_mask:]

    visible_patches = torch.gather(
        patches,
        dim=1,
        index=ids_keep.unsqueeze(-1).repeat(1, 1, D)
    )

    mask = torch.zeros(B, N, device=patches.device)
    mask.scatter_(1, ids_mask, 1)

    ids_shuffle = torch.cat([ids_keep, ids_mask], dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    return visible_patches, mask, ids_restore