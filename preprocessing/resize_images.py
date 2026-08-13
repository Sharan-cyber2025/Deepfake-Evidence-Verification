import os
from PIL import Image
from tqdm import tqdm

INPUT_REAL = "datasets/extracted_frames/real"
INPUT_FAKE = "datasets/extracted_frames/fake"

OUTPUT_REAL = "datasets/resized_frames/real"
OUTPUT_FAKE = "datasets/resized_frames/fake"

os.makedirs(OUTPUT_REAL, exist_ok=True)
os.makedirs(OUTPUT_FAKE, exist_ok=True)

SIZE = (224, 224)


def resize_images(input_folder, output_folder):
    images = [f for f in os.listdir(input_folder) if f.endswith(".jpg")]

    print(f"Found {len(images)} images in {input_folder}")

    for image_name in tqdm(images):
        image_path = os.path.join(input_folder, image_name)

        img = Image.open(image_path)
        img = img.resize(SIZE)

        save_path = os.path.join(output_folder, image_name)
        img.save(save_path)


print("Resizing REAL images...")
resize_images(INPUT_REAL, OUTPUT_REAL)

print("Resizing FAKE images...")
resize_images(INPUT_FAKE, OUTPUT_FAKE)

print("\nDone! All images resized to 224x224.")