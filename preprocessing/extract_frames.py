import cv2
import os


REAL_VIDEO_FOLDER = "datasets/FaceForensics++_C23/original"
FAKE_VIDEO_FOLDER = "datasets/FaceForensics++_C23/Deepfakes"


OUTPUT_REAL = "datasets/extracted_frames/real"
OUTPUT_FAKE = "datasets/extracted_frames/fake"

os.makedirs(OUTPUT_REAL, exist_ok=True)
os.makedirs(OUTPUT_FAKE, exist_ok=True)


def extract_frames(video_folder, output_folder, label):
    if not os.path.exists(video_folder):
        print(f"❌ Folder not found: {video_folder}")
        return

    video_files = [f for f in os.listdir(video_folder) if f.endswith(".mp4")]

    print(f"\nFound {len(video_files)} {label} videos")

    for video in video_files:
        video_path = os.path.join(video_folder, video)

        cap = cv2.VideoCapture(video_path)

        frame_count = 0
        saved_count = 0

        while True:
            success, frame = cap.read()

            if not success:
                break

            # Save every 10th frame
            if frame_count % 10 == 0:
                filename = f"{os.path.splitext(video)[0]}_{saved_count}.jpg"
                save_path = os.path.join(output_folder, filename)

                cv2.imwrite(save_path, frame)
                saved_count += 1

            frame_count += 1

        cap.release()

        print(f"✅ {video} -> {saved_count} frames extracted")


print("========== EXTRACTING REAL VIDEOS ==========")
extract_frames(REAL_VIDEO_FOLDER, OUTPUT_REAL, "Real")

print("\n========== EXTRACTING FAKE VIDEOS ==========")
extract_frames(FAKE_VIDEO_FOLDER, OUTPUT_FAKE, "Fake")

print("\n🎉 Frame extraction completed successfully!")