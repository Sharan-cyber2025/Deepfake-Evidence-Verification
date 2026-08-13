import cv2
import numpy as np


def analyze_heatmap(heatmap, landmarks, image_width, image_height):
    """
    Analyze Grad-CAM heatmap using facial landmark regions.
    Returns suspicious regions and their importance scores.
    """

    regions = {
        "forehead": [],
        "left_eye": [],
        "right_eye": [],
        "nose": [],
        "mouth": [],
        "left_cheek": [],
        "right_cheek": [],
        "chin": []
    }

    # MediaPipe landmark groups
    region_indices = {
        "left_eye": [
            33, 133, 157, 158, 159, 160, 161, 173
        ],

        "right_eye": [
            362, 263, 384, 385, 386, 387, 388, 466
        ],

        "nose": [
            1, 2, 4, 5, 6, 19, 94, 168
        ],

        "mouth": [
            61, 146, 91, 181, 84, 17,
            314, 405, 321, 375, 291
        ],

        "left_cheek": [
            50, 101, 118, 119, 100
        ],

        "right_cheek": [
            280, 330, 347, 348, 329
        ],

        "forehead": [
            10, 67, 103, 109, 108
        ],

        "chin": [
            152, 148, 176, 149, 150
        ]
    }

    for region, indices in region_indices.items():

        values = []

        for idx in indices:

            if idx >= len(landmarks):
                continue

            x = int(landmarks[idx][0] * image_width)
            y = int(landmarks[idx][1] * image_height)

            if 0 <= x < image_width and 0 <= y < image_height:
                values.append(heatmap[y, x])

        if values:
            regions[region] = float(np.mean(values))

    # Normalize scores
    scores = list(regions.values())

    if scores:
        max_score = max(scores)

        if max_score > 0:
            for region in regions:
                regions[region] = regions[region] / max_score

    # Sort regions
    suspicious_regions = sorted(
        regions.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return suspicious_regions


def generate_explanation(prediction, confidence, region_scores):

    top_regions = [
        (region, score)
        for region, score in region_scores
        if score > 0.45
    ]

    if prediction.lower() == "fake":

        if top_regions:

            names = [r[0].replace("_", " ") for r in top_regions[:3]]

            reason = (
                "The model classified the image as potentially manipulated "
                "because the strongest activation patterns were detected "
                f"around the {', '.join(names)}."
            )

            return reason

        return (
            "The model classified the image as potentially manipulated "
            "because abnormal visual patterns were detected."
        )

    else:

        if top_regions:

            names = [r[0].replace("_", " ") for r in top_regions[:3]]

            return (
                "The model classified the image as real. "
                "Although some facial regions produced activation, "
                f"no strong manipulation pattern was detected. "
                f"The most responsive regions were the {', '.join(names)}."
            )

        return (
            "The model classified the image as real because "
            "no significant manipulation pattern was detected."
        )