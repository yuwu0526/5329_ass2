# ============================================================
# Edge-Prioritized Patch Masking
# This file implements edge-prioritized masking using Sobel filters.
#
# Patches with stronger edge responses are masked first.
#
# Mask convention:
#   0 = visible patch
#   1 = masked patch
# ============================================================

import torch
import torch.nn.functional as F


def compute_patch_edge_scores(images, patch_size=16):
    """
    Compute edge strength score for each patch using Sobel filters.

    Args:
        images: Tensor of shape [B, 3, H, W]
            Input images.
        patch_size: int
            Patch size used by ViT/MAE.

    Returns:
        patch_scores: Tensor of shape [B, N]
            Average edge strength for each patch.
    """

    B, C, H, W = images.shape

    # Convert RGB images to grayscale by channel averaging.
    gray = images.mean(dim=1, keepdim=True)

    # Sobel kernels for horizontal and vertical gradients.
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

    # Compute image gradients.
    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)

    # Edge magnitude.
    edge_strength = torch.sqrt(grad_x ** 2 + grad_y ** 2)

    h = H // patch_size
    w = W // patch_size

    # Divide edge map into patch regions.
    patch_edges = edge_strength.reshape(
        B,
        1,
        h,
        patch_size,
        w,
        patch_size
    )

    patch_edges = patch_edges.permute(0, 2, 4, 3, 5, 1)

    # Average edge strength inside each patch.
    patch_scores = patch_edges.reshape(
        B,
        h * w,
        patch_size * patch_size
    ).mean(dim=-1)

    return patch_scores


def edge_masking(images, patches, mask_ratio=0.75, patch_size=16):
    """
    Mask patches with high edge strength first.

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

    # Compute patch-level edge scores.
    patch_scores = compute_patch_edge_scores(
        images,
        patch_size=patch_size
    )

    # Higher edge score means the patch is more likely to be masked.
    ids_sorted = torch.argsort(
        patch_scores,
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