# ============================================================
# Extract Encoder Features for Different Masking Strategies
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

from configs.experiment_config import (
    DATA_ROOT,
    IMAGE_SIZE,
    BATCH_SIZE,
    PATCH_SIZE,
    DEFAULT_MASK_RATIO,
)

from models.encoder import build_encoder

from utils.feature_extractor import (
    extract_encoder_features,
    save_features,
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

encoder = build_encoder(device)

mask_strategies = [
    "random",
    "block",
    "edge",
    "structure",
]

for strategy in mask_strategies:
    print(f"Extracting features for {strategy} masking...")

    features, labels = extract_encoder_features(
        encoder=encoder,
        dataloader=trainloader,
        device=device,
        mask_strategy=strategy,
        mask_ratio=DEFAULT_MASK_RATIO,
        patch_size=PATCH_SIZE,
        image_size=IMAGE_SIZE,
        max_batches=5,
    )

    save_path = f"features/{strategy}_features.pt"

    save_features(
        features,
        labels,
        save_path,
    )

    print(f"{strategy} features shape:", features.shape)

print("All feature extraction finished successfully.")