# ============================================================
# DEEPFAKE EVIDENCE VERIFICATION
# MODEL EVALUATION
# ============================================================

import os
import sys
import torch
import numpy as np

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ------------------------------------------------------------
# PROJECT PATH
# ------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "best_model.pth"
)

TEST_PATH = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "test"
)

# ------------------------------------------------------------
# IMPORT MODEL
# ------------------------------------------------------------

sys.path.insert(0, PROJECT_ROOT)

try:
    from models.model import DeepfakeDetector
except ImportError:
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

print()
print("=" * 60)
print("DEEPFAKE EVIDENCE VERIFICATION - MODEL EVALUATION")
print("=" * 60)

print(f"\nUsing device : {device}")
print(f"Model path   : {MODEL_PATH}")
print(f"Test path    : {TEST_PATH}")


# ============================================================
# CHECK FILES
# ============================================================

if not os.path.isfile(MODEL_PATH):
    print("\n❌ ERROR: Model file was not found.")
    print(MODEL_PATH)
    sys.exit(1)

print("\n✅ Model file found.")

if not os.path.isdir(TEST_PATH):
    print("\n❌ ERROR: Test dataset was not found.")
    print(TEST_PATH)
    sys.exit(1)

print("✅ Test dataset found.")


# ============================================================
# IMAGE TRANSFORMS
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# TEST DATASET
# ============================================================

test_dataset = datasets.ImageFolder(
    TEST_PATH,
    transform=transform
)

print(f"\nTest images : {len(test_dataset)}")
print(f"Classes     : {test_dataset.classes}")
print(f"Class map   : {test_dataset.class_to_idx}")


# ============================================================
# VERIFY CLASS MAPPING
# ============================================================

expected_classes = {"fake": 0, "real": 1}

if test_dataset.class_to_idx != expected_classes:

    print("\n⚠️ WARNING: Dataset class mapping is different!")

    print(
        "Expected:",
        expected_classes
    )

    print(
        "Found:",
        test_dataset.class_to_idx
    )

else:

    print("\n✅ Class mapping verified:")
    print("0 = FAKE")
    print("1 = REAL")


# ============================================================
# DATA LOADER
# ============================================================

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


# ============================================================
# CREATE MODEL
# ============================================================

print("\nCreating EfficientNet-B0 model...")

try:
    model = DeepfakeDetector()
except TypeError:

    # Some versions of the model may require num_classes
    model = DeepfakeDetector(num_classes=2)

model = model.to(device)

print("✅ Model created.")


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("\nLoading trained checkpoint...")

try:

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

except TypeError:

    # Compatibility fallback
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )


# ============================================================
# EXTRACT STATE DICT
# ============================================================

if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]

        print("Checkpoint format : model_state_dict")

    elif "state_dict" in checkpoint:

        state_dict = checkpoint["state_dict"]

        print("Checkpoint format : state_dict")

    elif "model" in checkpoint and isinstance(
        checkpoint["model"],
        dict
    ):

        state_dict = checkpoint["model"]

        print("Checkpoint format : model")

    else:

        # The checkpoint itself is probably the state_dict
        state_dict = checkpoint

        print("Checkpoint format : direct state_dict")

else:

    print("\n❌ ERROR: Unsupported checkpoint format.")
    print(type(checkpoint))
    sys.exit(1)


# ============================================================
# REMOVE NON-WEIGHT METADATA
# ============================================================

clean_state_dict = {}

for key, value in state_dict.items():

    # Ignore metadata
    if key in [
        "class_to_idx",
        "classes",
        "epoch",
        "accuracy",
        "val_accuracy",
        "best_accuracy"
    ]:
        continue

    # Only tensor parameters belong in state_dict
    if torch.is_tensor(value):
        clean_state_dict[key] = value


state_dict = clean_state_dict


# ============================================================
# LOAD WEIGHTS
# ============================================================

print(
    f"Checkpoint parameters : {len(state_dict)}"
)

loaded = False


# ------------------------------------------------------------
# ATTEMPT 1
# Direct loading
# ------------------------------------------------------------

try:

    model.load_state_dict(
        state_dict,
        strict=True
    )

    print(
        "✅ Model weights loaded successfully "
        "(direct match)."
    )

    loaded = True

except RuntimeError as e:

    print(
        "\n⚠️ Direct loading did not match."
    )

    print(
        "Trying compatible checkpoint format..."
    )


# ------------------------------------------------------------
# ATTEMPT 2
# Add "model." prefix
# ------------------------------------------------------------

if not loaded:

    prefixed_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("model."):
            new_key = key
        else:
            new_key = "model." + key

        prefixed_state_dict[new_key] = value

    try:

        model.load_state_dict(
            prefixed_state_dict,
            strict=True
        )

        print(
            "✅ Model weights loaded successfully "
            "(model. prefix)."
        )

        loaded = True

    except RuntimeError:

        pass


# ------------------------------------------------------------
# ATTEMPT 3
# Remove "model." prefix
# ------------------------------------------------------------

if not loaded:

    stripped_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("model."):
            new_key = key[len("model."):]
        else:
            new_key = key

        stripped_state_dict[new_key] = value

    try:

        model.load_state_dict(
            stripped_state_dict,
            strict=True
        )

        print(
            "✅ Model weights loaded successfully "
            "(removed model. prefix)."
        )

        loaded = True

    except RuntimeError:

        pass


# ------------------------------------------------------------
# FINAL FALLBACK
# ------------------------------------------------------------

if not loaded:

    print(
        "\n⚠️ Exact checkpoint matching failed."
    )

    print(
        "Trying non-strict loading..."
    )

    try:

        result = model.load_state_dict(
            state_dict,
            strict=False
        )

        print(
            "\nMissing keys:",
            len(result.missing_keys)
        )

        print(
            "Unexpected keys:",
            len(result.unexpected_keys)
        )

        if len(result.missing_keys) == 0:

            loaded = True

        else:

            print("\nMissing model keys:")

            for key in result.missing_keys[:20]:
                print("  ", key)

    except Exception as e:

        print("\n❌ Could not load model.")
        print(e)

        sys.exit(1)


if not loaded:

    print(
        "\n❌ MODEL LOADING FAILED."
    )

    print(
        "\nThe checkpoint architecture does not match "
        "DeepfakeDetector."
    )

    sys.exit(1)


# ============================================================
# EVALUATION MODE
# ============================================================

model.eval()

print("\n" + "=" * 60)
print("STARTING TEST EVALUATION")
print("=" * 60)


# ============================================================
# PREDICTIONS
# ============================================================

all_labels = []
all_predictions = []
all_probabilities = []

total_images = len(test_dataset)

processed = 0
correct = 0


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)

        # Some models may return tuple/list
        if isinstance(outputs, (tuple, list)):
            outputs = outputs[0]

        # Convert logits to probabilities
        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        # Statistics
        batch_correct = (
            predictions == labels
        ).sum().item()

        correct += batch_correct

        processed += labels.size(0)

        # Move to CPU
        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

        # Progress
        if (
            processed % 640 == 0
            or processed == total_images
        ):

            current_accuracy = (
                correct / processed
            ) * 100

            print(
                f"Processed {processed}/{total_images} "
                f"images | "
                f"Accuracy: {current_accuracy:.2f}%"
            )


# ============================================================
# NUMPY ARRAYS
# ============================================================

y_true = np.array(all_labels)
y_pred = np.array(all_predictions)
y_prob = np.array(all_probabilities)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

fake_correct = cm[0][0]
fake_wrong = cm[0][1]

real_wrong = cm[1][0]
real_correct = cm[1][1]


# ============================================================
# CLASS METRICS
# ============================================================

class_report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["FAKE", "REAL"],
    zero_division=0
)


# ============================================================
# RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print(
    f"\nTest Accuracy   : {accuracy * 100:.2f}%"
)

print(
    f"Macro Precision : {precision * 100:.2f}%"
)

print(
    f"Macro Recall    : {recall * 100:.2f}%"
)

print(
    f"Macro F1 Score  : {f1 * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(class_report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(
    """
                 PREDICTED
              FAKE       REAL
"""
)

print(
    f"ACTUAL FAKE   {fake_correct:6d}   {fake_wrong:6d}"
)

print(
    f"ACTUAL REAL   {real_wrong:6d}   {real_correct:6d}"
)


# ============================================================
# DETAILED INTERPRETATION
# ============================================================

print("\n" + "=" * 60)
print("DETAILED DETECTION RESULTS")
print("=" * 60)

print(
    f"\nCorrect predictions   : "
    f"{correct}/{total_images}"
)

print(
    f"Incorrect predictions : "
    f"{total_images - correct}/{total_images}"
)

print("\nFAKE detection:")
print(
    f"  Correctly identified fake : {fake_correct}"
)

print(
    f"  Fake incorrectly called real : {fake_wrong}"
)

print("\nREAL detection:")
print(
    f"  Correctly identified real : {real_correct}"
)

print(
    f"  Real incorrectly called fake : {real_wrong}"
)


# ============================================================
# SAVE EVALUATION REPORT
# ============================================================

REPORT_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "evaluation_report.txt"
)

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as report:

    report.write(
        "DEEPFAKE EVIDENCE VERIFICATION\n"
    )

    report.write(
        "MODEL EVALUATION REPORT\n\n"
    )

    report.write(
        f"Test Images: {total_images}\n"
    )

    report.write(
        f"Accuracy: {accuracy * 100:.2f}%\n"
    )

    report.write(
        f"Macro Precision: {precision * 100:.2f}%\n"
    )

    report.write(
        f"Macro Recall: {recall * 100:.2f}%\n"
    )

    report.write(
        f"Macro F1: {f1 * 100:.2f}%\n\n"
    )

    report.write(
        "CONFUSION MATRIX\n"
    )

    report.write(
        f"FAKE -> FAKE: {fake_correct}\n"
    )

    report.write(
        f"FAKE -> REAL: {fake_wrong}\n"
    )

    report.write(
        f"REAL -> FAKE: {real_wrong}\n"
    )

    report.write(
        f"REAL -> REAL: {real_correct}\n\n"
    )

    report.write(
        "CLASSIFICATION REPORT\n"
    )

    report.write(class_report)


# ============================================================
# FINAL MESSAGE
# ============================================================

print(
    f"\n📄 Evaluation report saved to:"
)

print(REPORT_PATH)


print("\n" + "=" * 60)

if accuracy >= 0.90:

    print(
        "🟢 MODEL HAS STRONG TEST ACCURACY."
    )

elif accuracy >= 0.80:

    print(
        "🟡 MODEL HAS REASONABLE TEST ACCURACY."
    )

elif accuracy >= 0.70:

    print(
        "🟠 MODEL NEEDS IMPROVEMENT."
    )

else:

    print(
        "🔴 MODEL TEST ACCURACY IS TOO LOW."
    )

print("=" * 60)

print(
    "\nEvaluation completed."
)