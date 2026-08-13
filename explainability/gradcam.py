import os
import sys

import torch
import numpy as np

from PIL import Image

from torchvision import transforms

from models.model import DeepfakeDetector

from pytorch_grad_cam import GradCAM

from pytorch_grad_cam.utils.model_targets import (
    ClassifierOutputTarget
)

from pytorch_grad_cam.utils.image import (
    show_cam_on_image
)


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)


# ============================================================
# IMAGE PATH
# ============================================================

if len(sys.argv) < 2:

    print(
        "ERROR: No image path supplied."
    )

    sys.exit(1)


image_path = sys.argv[1]


if not os.path.exists(image_path):

    print(
        f"ERROR: Image not found: {image_path}"
    )

    sys.exit(1)


# ============================================================
# DEVICE
# ============================================================

if torch.backends.mps.is_available():

    device = torch.device("mps")

elif torch.cuda.is_available():

    device = torch.device("cuda")

else:

    device = torch.device("cpu")


# ============================================================
# MODEL
# ============================================================

model_path = os.path.join(
    PROJECT_ROOT,
    "models",
    "best_model.pth"
)

model = DeepfakeDetector().to(device)

model.load_state_dict(
    torch.load(
        model_path,
        map_location=device
    )
)

model.eval()


# ============================================================
# IMAGE
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


image = Image.open(
    image_path
).convert("RGB")


input_tensor = transform(
    image
).unsqueeze(0).to(device)


# ============================================================
# DETERMINE PREDICTED CLASS
# ============================================================

with torch.no_grad():

    output = model(
        input_tensor
    )

    predicted_class = (
        torch.argmax(
            output,
            dim=1
        ).item()
    )


# ============================================================
# TARGET LAYER
# ============================================================

target_layers = [
    model.model.features[-1]
]


# ============================================================
# GRAD-CAM
# ============================================================

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

targets = [
    ClassifierOutputTarget(
        predicted_class
    )
]


grayscale_cam = cam(
    input_tensor=input_tensor,
    targets=targets
)[0]


# ============================================================
# PREPARE IMAGE FOR CAM
# ============================================================

rgb_image = np.array(
    image.resize(
        (224, 224)
    )
).astype(
    np.float32
) / 255.0


# ============================================================
# CREATE HEATMAP
# ============================================================

visualization = show_cam_on_image(
    rgb_image,
    grayscale_cam,
    use_rgb=True
)


# ============================================================
# SAVE
# ============================================================

output_path = os.path.join(
    PROJECT_ROOT,
    "gradcam_result.jpg"
)


Image.fromarray(
    visualization
).save(
    output_path
)


print(
    f"Saved Grad-CAM result to: {output_path}"
)