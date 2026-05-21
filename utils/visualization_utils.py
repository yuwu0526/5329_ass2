# ============================================================
# Visualization and Patch Utility Functions
# ============================================================

import matplotlib.pyplot as plt
import numpy as np


def show_original_image(image):
    """
    Visualize original image.
    """
    plt.figure(figsize=(4, 4))
    plt.imshow(image.detach().cpu().permute(1, 2, 0).numpy())
    plt.title("Original Image")
    plt.axis("off")
    plt.show()


def show_masked_image(image):
    """
    Visualize masked image.
    """
    plt.figure(figsize=(4, 4))
    plt.imshow(image.detach().cpu().permute(1, 2, 0).numpy())
    plt.title("Masked Image")
    plt.axis("off")
    plt.show()


def save_image(image, path):
    """
    Save image to figures folder.
    """
    plt.figure(figsize=(4, 4))
    plt.imshow(image.detach().cpu().permute(1, 2, 0).numpy())
    plt.axis("off")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Image saved to {path}")


def show_original_image_no_new_figure(image, title="Image"):
    """
    Show image inside an existing matplotlib subplot.
    """
    image = image.detach().cpu().permute(1, 2, 0).numpy()
    image = np.clip(image, 0, 1)

    plt.imshow(image)
    plt.title(title)
    plt.axis("off")


def patchify(imgs, patch_size=16):
    """
    Convert images into patch tokens.

    Args:
        imgs: [B, C, H, W]

    Returns:
        patches: [B, N, D]
    """
    B, C, H, W = imgs.shape
    assert H == W
    assert H % patch_size == 0

    h = w = H // patch_size

    patches = imgs.reshape(B, C, h, patch_size, w, patch_size)
    patches = patches.permute(0, 2, 4, 3, 5, 1)
    patches = patches.reshape(B, h * w, patch_size * patch_size * C)

    return patches


def unpatchify(patches, patch_size=16, img_size=224):
    """
    Convert patch tokens back to images.

    Args:
        patches: [B, N, D]

    Returns:
        imgs: [B, C, H, W]
    """
    B, N, D = patches.shape
    h = w = img_size // patch_size
    C = 3

    imgs = patches.reshape(B, h, w, patch_size, patch_size, C)
    imgs = imgs.permute(0, 5, 1, 3, 2, 4)
    imgs = imgs.reshape(B, C, img_size, img_size)

    return imgs


def apply_mask_to_image(patches, mask, patch_size=16, img_size=224):
    """
    Apply patch mask and reconstruct masked image.

    Args:
        patches: [B, N, D]
        mask: [B, N], 0 = visible, 1 = masked

    Returns:
        masked_imgs: [B, C, H, W]
    """
    masked_patches = patches.clone()
    masked_patches[mask.bool()] = 0

    masked_imgs = unpatchify(masked_patches, patch_size, img_size)
    return masked_imgs


def compare_original_and_masked(original, masked):
    """
    Show original image and masked image side by side.
    """
    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    show_original_image_no_new_figure(original, "Original Image")

    plt.subplot(1, 2, 2)
    show_original_image_no_new_figure(masked, "Masked Image")

    plt.tight_layout()
    plt.show()