# ============================================================
# DEEPFAKE EVIDENCE VERIFICATION
# IMAGE PREDICTION
# ============================================================

import os
import sys
import torch
from torchvision import transforms
from PIL import Image

# Allow importing model.py from the models folder
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CURRENT_DIR)

if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from model import DeepfakeDetector


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = os.path.join(
    CURRENT_DIR,
    "best_model.pth"
)

# Class mapping used during training/evaluation
CLASS_NAMES = {
    0: "FAKE",
    1: "REAL"
}


# ============================================================
# DEVICE
# ============================================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("=" * 60)
print("DEEPFAKE EVIDENCE VERIFICATION - IMAGE PREDICTION")
print("=" * 60)

print(f"\nUsing device : {device}")
print(f"Model path   : {MODEL_PATH}")


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):
    print("\n❌ ERROR: Model file not found!")
    print(f"Expected location:\n{MODEL_PATH}")
    sys.exit(1)

print("✅ Model file found.")


# ============================================================
# CREATE MODEL
# ============================================================

print("\nCreating EfficientNet-B0 model...")

model = DeepfakeDetector()

model = model.to(device)

print("✅ Model created.")


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("\nLoading trained checkpoint...")

try:

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )

    # --------------------------------------------------------
    # Your trained model was saved as:
    #
    # {
    #     "model_state_dict": ...,
    #     "class_to_idx": ...
    # }
    # --------------------------------------------------------

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

        print("Checkpoint format : model_state_dict")

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        # Read class mapping if it exists
        if "class_to_idx" in checkpoint:
            print(
                f"Class mapping    : "
                f"{checkpoint['class_to_idx']}"
            )

    else:

        # Fallback in case checkpoint contains only weights
        print("Checkpoint format : direct state_dict")

        model.load_state_dict(
            checkpoint,
            strict=True
        )

    print("✅ Model weights loaded successfully.")

except Exception as e:

    print("\n❌ ERROR while loading model:")
    print(e)
    sys.exit(1)


# ============================================================
# EVALUATION MODE
# ============================================================

model.eval()

print("✅ Model set to evaluation mode.")


# ============================================================
# IMAGE TRANSFORMATION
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
# PREDICTION FUNCTION
# ============================================================

def predict_image(image_path):

    """
    Predict whether an image is FAKE or REAL.

    Returns:
        prediction
        confidence
        fake_probability
        real_probability
    """

    # --------------------------------------------------------
    # Check image path
    # --------------------------------------------------------

    if not os.path.exists(image_path):

        raise FileNotFoundError(
            f"Image file not found:\n{image_path}"
        )

    # --------------------------------------------------------
    # Open image
    # --------------------------------------------------------

    try:

        image = Image.open(image_path).convert("RGB")

    except Exception as e:

        raise RuntimeError(
            f"Unable to open image: {e}"
        )

    # --------------------------------------------------------
    # Transform image
    # --------------------------------------------------------

    image_tensor = transform(image)

    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0)

    # Move image to MPS/CPU
    image_tensor = image_tensor.to(device)

    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(image_tensor)

        # Convert logits to probabilities
        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        # Get highest probability
        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    # --------------------------------------------------------
    # Extract values
    # --------------------------------------------------------

    predicted_class = predicted_class.item()

    confidence = confidence.item()

    fake_probability = probabilities[0][0].item()

    real_probability = probabilities[0][1].item()

    prediction = CLASS_NAMES[predicted_class]

    return (
        prediction,
        confidence,
        fake_probability,
        real_probability
    )


# ============================================================
# DISPLAY RESULT
# ============================================================

def display_result(
    image_path,
    prediction,
    confidence,
    fake_probability,
    real_probability
):

    print("\n")
    print("=" * 60)
    print("                 PREDICTION RESULT")
    print("=" * 60)

    print(f"\nImage:")
    print(image_path)

    print("\n--------------------------------------------")

    if prediction == "FAKE":

        print("❌ Prediction : FAKE")

    else:

        print("✅ Prediction : REAL")

    print("--------------------------------------------")

    print(
        f"\nModel Confidence : "
        f"{confidence * 100:.2f}%"
    )

    print(
        f"Fake Probability : "
        f"{fake_probability * 100:.2f}%"
    )

    print(
        f"Real Probability : "
        f"{real_probability * 100:.2f}%"
    )

    print("\n--------------------------------------------")

    # --------------------------------------------------------
    # Evidence explanation
    # --------------------------------------------------------

    if prediction == "FAKE":

        print(
            "Evidence Summary:"
        )

        print(
            "The trained model detected visual patterns "
            "that are more consistent with the FAKE class."
        )

    else:

        print(
            "Evidence Summary:"
        )

        print(
            "The trained model detected visual patterns "
            "that are more consistent with the REAL class."
        )

    print("\n⚠️ Important:")
    print(
        "This result is an AI model prediction and should "
        "be treated as supporting evidence, not absolute "
        "proof of authenticity."
    )

    print("\n" + "=" * 60)


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    print("\n")
    print("=" * 60)
    print("             IMAGE VERIFICATION")
    print("=" * 60)

    # --------------------------------------------------------
    # Ask user for image path
    # --------------------------------------------------------

    image_path = input(
        "\nEnter image path: "
    ).strip()

    # Remove accidental quotes
    image_path = image_path.strip('"').strip("'")

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    try:

        (
            prediction,
            confidence,
            fake_probability,
            real_probability
        ) = predict_image(image_path)

        # ----------------------------------------------------
        # Display result
        # ----------------------------------------------------

        display_result(
            image_path,
            prediction,
            confidence,
            fake_probability,
            real_probability
        )

    except FileNotFoundError as e:

        print("\n❌ ERROR:")
        print(e)

    except Exception as e:

        print("\n❌ PREDICTION ERROR:")
        print(e)

        print(
            "\nPlease make sure that:"
        )

        print(
            "1. The image path is correct."
        )

        print(
            "2. best_model.pth exists."
        )

        print(
            "3. model.py has not been changed."
        )