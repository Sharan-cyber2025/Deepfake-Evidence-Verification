import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloaders
from model import DeepfakeDetector


# ============================================================
# DEVICE
# ============================================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("\n========================================")
print("DEVICE")
print("========================================")
print("Using device:", device)


# ============================================================
# PATH
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model.pth")

print("\nModel will be saved to:")
print(MODEL_PATH)


# ============================================================
# DATASET
# ============================================================

train_loader, val_loader, test_loader = get_dataloaders()

print("\n========================================")
print("DATASET")
print("========================================")

print("Training images   :", len(train_loader.dataset))
print("Validation images :", len(val_loader.dataset))
print("Test images       :", len(test_loader.dataset))

print("Class mapping     :", train_loader.dataset.class_to_idx)

if train_loader.dataset.class_to_idx != {"fake": 0, "real": 1}:
    raise RuntimeError(
        "\nERROR: Expected class mapping {'fake': 0, 'real': 1}\n"
        f"Found: {train_loader.dataset.class_to_idx}"
    )

print("\nClass mapping verified:")
print("0 = FAKE")
print("1 = REAL")


# ============================================================
# MODEL
# ============================================================

print("\n========================================")
print("MODEL")
print("========================================")

model = DeepfakeDetector().to(device)

print("EfficientNet-B0 loaded with ImageNet weights.")


# ============================================================
# STAGE 1
# TRAIN CLASSIFIER HEAD
# ============================================================

print("\n========================================")
print("STAGE 1")
print("Training classifier head")
print("========================================")

for param in model.model.features.parameters():
    param.requires_grad = False

for param in model.model.classifier.parameters():
    param.requires_grad = True


criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.model.classifier.parameters(),
    lr=1e-3,
    weight_decay=1e-4
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1
)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if (batch_index + 1) % 100 == 0:
            print(
                f"Batch {batch_index + 1}/{len(loader)}",
                end="\r"
            )

    loss = running_loss / len(loader)
    accuracy = 100.0 * correct / total

    return loss, accuracy


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate(model, loader, criterion):

    model.eval()

    running_loss = 0.0

    correct = 0
    total = 0

    fake_total = 0
    fake_correct = 0

    real_total = 0
    real_correct = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            fake_mask = labels == 0
            real_mask = labels == 1

            fake_total += fake_mask.sum().item()
            real_total += real_mask.sum().item()

            fake_correct += (
                (predictions[fake_mask] == 0).sum().item()
            )

            real_correct += (
                (predictions[real_mask] == 1).sum().item()
            )

    loss = running_loss / len(loader)

    accuracy = 100.0 * correct / total

    fake_recall = (
        100.0 * fake_correct / fake_total
        if fake_total > 0 else 0
    )

    real_recall = (
        100.0 * real_correct / real_total
        if real_total > 0 else 0
    )

    return loss, accuracy, fake_recall, real_recall


# ============================================================
# SAVE FUNCTION
# ============================================================

def save_model(model, path):

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_to_idx": {
                "fake": 0,
                "real": 1
            }
        },
        path
    )


# ============================================================
# STAGE 1 TRAINING
# ============================================================

best_val_accuracy = 0.0
best_state = None

STAGE1_EPOCHS = 2

for epoch in range(STAGE1_EPOCHS):

    print("\n")
    print("========================================")
    print(f"STAGE 1 - EPOCH {epoch + 1}/{STAGE1_EPOCHS}")
    print("========================================")

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    val_loss, val_accuracy, fake_recall, real_recall = validate(
        model,
        val_loader,
        criterion
    )

    scheduler.step(val_loss)

    print("\nTraining Loss      :", f"{train_loss:.4f}")
    print("Training Accuracy  :", f"{train_accuracy:.2f}%")
    print("Validation Loss    :", f"{val_loss:.4f}")
    print("Validation Accuracy:", f"{val_accuracy:.2f}%")
    print("FAKE Recall        :", f"{fake_recall:.2f}%")
    print("REAL Recall        :", f"{real_recall:.2f}%")

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_state = copy.deepcopy(model.state_dict())

        print("\n✅ BEST MODEL UPDATED")


# ============================================================
# STAGE 2
# FINE-TUNE ENTIRE NETWORK
# ============================================================

print("\n========================================")
print("STAGE 2")
print("Fine-tuning entire EfficientNet")
print("========================================")

for param in model.model.features.parameters():
    param.requires_grad = True

optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-4
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


# ============================================================
# STAGE 2 TRAINING
# ============================================================

STAGE2_EPOCHS = 8

for epoch in range(STAGE2_EPOCHS):

    print("\n")
    print("========================================")
    print(f"STAGE 2 - EPOCH {epoch + 1}/{STAGE2_EPOCHS}")
    print("========================================")

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    val_loss, val_accuracy, fake_recall, real_recall = validate(
        model,
        val_loader,
        criterion
    )

    scheduler.step(val_loss)

    print("\nTraining Loss      :", f"{train_loss:.4f}")
    print("Training Accuracy  :", f"{train_accuracy:.2f}%")
    print("Validation Loss    :", f"{val_loss:.4f}")
    print("Validation Accuracy:", f"{val_accuracy:.2f}%")
    print("FAKE Recall        :", f"{fake_recall:.2f}%")
    print("REAL Recall        :", f"{real_recall:.2f}%")

    # --------------------------------------------------------
    # SAVE BASED ON VALIDATION ACCURACY
    # --------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        best_state = copy.deepcopy(
            model.state_dict()
        )

        print("\n✅ BEST MODEL UPDATED")


# ============================================================
# RESTORE BEST MODEL
# ============================================================

if best_state is not None:

    model.load_state_dict(best_state)

    save_model(
        model,
        MODEL_PATH
    )

    print("\n========================================")
    print("BEST MODEL SAVED")
    print("========================================")

    print(
        f"Best Validation Accuracy: "
        f"{best_val_accuracy:.2f}%"
    )

    print("Model path:", MODEL_PATH)

else:

    raise RuntimeError(
        "No valid model was produced."
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n========================================")
print("TRAINING COMPLETED")
print("========================================")

print("Best Validation Accuracy:",
      f"{best_val_accuracy:.2f}%")

print("Saved model:")
print(MODEL_PATH)