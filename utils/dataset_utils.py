# ============================================================
# Dataset Utilities
# ============================================================

import torchvision
import torchvision.transforms as transforms


def build_dataset(
    dataset_name="cifar10",
    data_root="./data",
    train=True,
    image_size=224,
):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    if dataset_name == "cifar10":
        dataset = torchvision.datasets.CIFAR10(
            root=data_root,
            train=train,
            download=True,
            transform=transform,
        )

    elif dataset_name == "oxford_pets":
        split = "trainval" if train else "test"

        dataset = torchvision.datasets.OxfordIIITPet(
            root=data_root,
            split=split,
            download=True,
            transform=transform,
        )

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return dataset