import os
import random
import shutil

random.seed(42)

SOURCE_REAL = "datasets/resized_frames/real"
SOURCE_FAKE = "datasets/resized_frames/fake"

DESTINATION = "datasets"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def split_dataset(source_folder, label):

    images = [f for f in os.listdir(source_folder) if f.endswith(".jpg")]

    random.shuffle(images)

    total = len(images)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, image_list in splits.items():

        save_folder = os.path.join(
            DESTINATION,
            split_name,
            label
        )

        os.makedirs(save_folder, exist_ok=True)

        for image in image_list:
            shutil.copy(
                os.path.join(source_folder, image),
                os.path.join(save_folder, image)
            )

        print(f"{split_name}/{label} : {len(image_list)} images")


print("\nSplitting REAL images...")
split_dataset(SOURCE_REAL, "real")

print("\nSplitting FAKE images...")
split_dataset(SOURCE_FAKE, "fake")

print("\nDataset splitting completed!")