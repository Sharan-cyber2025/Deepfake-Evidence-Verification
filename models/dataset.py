from torchvision import datasets, transforms
from torch.utils.data import DataLoader

IMAGE_SIZE = 224
BATCH_SIZE = 32

# ImageNet normalization because EfficientNet-B0 is pretrained on ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])

train_dataset = datasets.ImageFolder(
    root="datasets/train",
    transform=train_transform
)

validation_dataset = datasets.ImageFolder(
    root="datasets/validation",
    transform=test_transform
)

test_dataset = datasets.ImageFolder(
    root="datasets/test",
    transform=test_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


def get_dataloaders():
    return train_loader, validation_loader, test_loader


if __name__ == "__main__":
    print("========== DATASET SUMMARY ==========")

    print(f"Train Images      : {len(train_dataset)}")
    print(f"Validation Images : {len(validation_dataset)}")
    print(f"Test Images       : {len(test_dataset)}")

    print(f"Classes           : {train_dataset.classes}")
    print(f"Class Mapping     : {train_dataset.class_to_idx}")