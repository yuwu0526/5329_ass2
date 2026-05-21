# ============================================================
# Block Patch Masking
# This file implements block-wise patch masking.
#
# Mask convention:
#   0 = visible patch
#   1 = masked patch
# ============================================================

import torch


def block_masking(patches, mask_ratio=0.75, grid_size=14, block_size=4):
    """
    Apply block-wise masking to patch tokens.

    Instead of masking isolated random patches, this method masks
    spatially contiguous square blocks on the patch grid.

    Args:
        patches: Tensor of shape [B, N, D]
            Patch tokens.
        mask_ratio: float
            Proportion of patches to mask.
        grid_size: int
            Height/width of patch grid. For 224x224 images with patch size 16,
            grid_size = 14.
        block_size: int
            Side length of each square block on the patch grid.

    Returns:
        visible_patches: Tensor of shape [B, N_visible, D]
        mask: Tensor of shape [B, N]
            0 = visible, 1 = masked.
        ids_restore: Tensor of shape [B, N]
            Indices used to restore original patch order.
    """

    B, N, D = patches.shape
    assert N == grid_size * grid_size

    num_mask = int(N * mask_ratio)
    masks = torch.zeros(B, N, device=patches.device)

    for b in range(B):
        # Create a 2D patch grid mask for one image.
        mask_grid = torch.zeros(grid_size, grid_size, device=patches.device)

        # Randomly place square blocks until the required number
        # of masked patches is reached.
        while mask_grid.sum() < num_mask:
            top = torch.randint(
                0,
                grid_size - block_size + 1,
                (1,)
            ).item()

            left = torch.randint(
                0,
                grid_size - block_size + 1,
                (1,)
            ).item()

            mask_grid[
                top:top + block_size,
                left:left + block_size
            ] = 1

        mask_flat = mask_grid.flatten()

        # If block placement masks too many patches, randomly keep
        # only num_mask masked positions.
        if mask_flat.sum() > num_mask:
            masked_indices = torch.where(mask_flat == 1)[0]

            keep_masked = masked_indices[
                torch.randperm(
                    len(masked_indices),
                    device=patches.device
                )[:num_mask]
            ]

            new_mask = torch.zeros_like(mask_flat)
            new_mask[keep_masked] = 1
            mask_flat = new_mask

        masks[b] = mask_flat

    # Sort mask values: visible patches are 0, masked patches are 1.
    ids_sorted = torch.argsort(masks, dim=1)

    ids_keep = ids_sorted[:, :N - num_mask]
    ids_mask = ids_sorted[:, N - num_mask:]

    visible_patches = torch.gather(
        patches,
        dim=1,
        index=ids_keep.unsqueeze(-1).repeat(1, 1, D)
    )

    ids_shuffle = torch.cat([ids_keep, ids_mask], dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    return visible_patches, masks, ids_restore