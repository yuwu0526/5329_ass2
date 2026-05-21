# ============================================================
# Random Patch Masking
# This file implements standard random patch masking.
#
# Mask convention:
#   0 = visible patch
#   1 = masked patch
# ============================================================

import torch


def random_masking(patches, mask_ratio=0.75):
    """
    Randomly mask patch tokens.

    Args:
        patches: Tensor of shape [B, N, D]
            B = batch size
            N = number of patches
            D = patch dimension
        mask_ratio: float
            Proportion of patches to mask.

    Returns:
        visible_patches: Tensor of shape [B, N_visible, D]
            Patches kept for the encoder.
        mask: Tensor of shape [B, N]
            Binary mask in original patch order.
            0 = visible, 1 = masked.
        ids_restore: Tensor of shape [B, N]
            Indices used to restore shuffled patches back to original order.
    """

    B, N, D = patches.shape
    len_keep = int(N * (1 - mask_ratio))

    # Generate random noise for each patch.
    # Smaller noise values are kept as visible patches.
    noise = torch.rand(B, N, device=patches.device)

    # Sort patches by random noise.
    ids_shuffle = torch.argsort(noise, dim=1)

    # Inverse permutation for restoring original order.
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    # Select visible patches.
    ids_keep = ids_shuffle[:, :len_keep]

    visible_patches = torch.gather(
        patches,
        dim=1,
        index=ids_keep.unsqueeze(-1).repeat(1, 1, D)
    )

    # Create mask: first len_keep are visible, remaining are masked.
    mask = torch.ones([B, N], device=patches.device)
    mask[:, :len_keep] = 0

    # Restore mask to original patch order.
    mask = torch.gather(mask, dim=1, index=ids_restore)

    return visible_patches, mask, ids_restore