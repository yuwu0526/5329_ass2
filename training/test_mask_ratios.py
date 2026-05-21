# ============================================================
# Test Masking Ratios
# Original | 50% | 75% | 90%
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
    MASK_RATIOS,
)

from masks.random_mask import random_masking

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

plt.figure(figsize=(16, 4))

plt.subplot(1, 4, 1)
show_original_image_no_new_figure(images[0], "Original")

for idx, ratio in enumerate(MASK_RATIOS):
    _, mask, _ = random_masking(
        patches,
        mask_ratio=ratio,
    )

    masked_images = apply_mask_to_image(
        patches,
        mask,
        patch_size=PATCH_SIZE,
        img_size=IMAGE_SIZE,
    )

    plt.subplot(1, 4, idx + 2)
    show_original_image_no_new_figure(
        masked_images[0],
        f"Random {int(ratio * 100)}%"
    )

plt.tight_layout()

os.makedirs("figures", exist_ok=True)
plt.savefig("figures/random_mask_ratios.png", bbox_inches="tight", dpi=150)

plt.show()

print("Saved figure to figures/random_mask_ratios.png")
print("Mask ratio test finished successfully.")