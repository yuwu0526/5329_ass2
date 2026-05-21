# ============================================================
# Compare All Masking Strategies
# Original | Random | Block | Edge | Structure
# ============================================================

import os
import sys

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from configs.experiment_config import (
    DATA_ROOT,
    IMAGE_SIZE,
    BATCH_SIZE,
    PATCH_SIZE,
    DEFAULT_MASK_RATIO,
)

from masks.random_mask import random_masking
from masks.block_mask import block_masking
from masks.edge_mask import edge_masking
from masks.structure_mask import structure_masking

from utils.visualization_utils import (
    patchify,
    apply_mask_to_image,
    show_original_image_no_new_figure,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])

trainset = torchvision.datasets.CIFAR10(
    root=DATA_ROOT,
    train=True,
    download=True,
    transform=transform,
)

trainloader = DataLoader(
    trainset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

images, labels = next(iter(trainloader))
images = images.to(device)

patches = patchify(images, PATCH_SIZE)

_, random_mask, _ = random_masking(
    patches,
    mask_ratio=DEFAULT_MASK_RATIO,
)

_, block_mask, _ = block_masking(
    patches,
    mask_ratio=DEFAULT_MASK_RATIO,
    grid_size=IMAGE_SIZE // PATCH_SIZE,
    block_size=4,
)

_, edge_mask, _ = edge_masking(
    images,
    patches,
    mask_ratio=DEFAULT_MASK_RATIO,
    patch_size=PATCH_SIZE,
)

_, structure_mask, _ = structure_masking(
    images,
    patches,
    mask_ratio=DEFAULT_MASK_RATIO,
    patch_size=PATCH_SIZE,
)

random_masked_images = apply_mask_to_image(
    patches,
    random_mask,
    patch_size=PATCH_SIZE,
    img_size=IMAGE_SIZE,
)

block_masked_images = apply_mask_to_image(
    patches,
    block_mask,
    patch_size=PATCH_SIZE,
    img_size=IMAGE_SIZE,
)

edge_masked_images = apply_mask_to_image(
    patches,
    edge_mask,
    patch_size=PATCH_SIZE,
    img_size=IMAGE_SIZE,
)

structure_masked_images = apply_mask_to_image(
    patches,
    structure_mask,
    patch_size=PATCH_SIZE,
    img_size=IMAGE_SIZE,
)

plt.figure(figsize=(20, 4))

plt.subplot(1, 5, 1)
show_original_image_no_new_figure(images[0], "Original")

plt.subplot(1, 5, 2)
show_original_image_no_new_figure(random_masked_images[0], "Random")

plt.subplot(1, 5, 3)
show_original_image_no_new_figure(block_masked_images[0], "Block")

plt.subplot(1, 5, 4)
show_original_image_no_new_figure(edge_masked_images[0], "Edge")

plt.subplot(1, 5, 5)
show_original_image_no_new_figure(structure_masked_images[0], "Structure")

plt.tight_layout()

os.makedirs("figures", exist_ok=True)
plt.savefig("figures/mask_comparison_all.png", bbox_inches="tight", dpi=150)

plt.show()

print("Saved figure to figures/mask_comparison_all.png")
print("All mask comparison finished successfully.")