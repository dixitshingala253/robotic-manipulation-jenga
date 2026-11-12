
import cv2
import numpy as np
import os
import csv

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

DATA_DIR = (
    "/Users/dixitshingala/Desktop/Project/Code/"
    "New Project/jenga_perception/calibration/camera_swapped_pairs"
)

OUTPUT_DIR = os.path.join(DATA_DIR, "cam1_corner_review")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SQUARES_X = 18
SQUARES_Y = 11
SQUARE_LENGTH = 0.021
MARKER_LENGTH = 0.015

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_100
)

board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    SQUARE_LENGTH,
    MARKER_LENGTH,
    dictionary
)

detector_params = cv2.aruco.DetectorParameters()

# --------------------------------------------------
# DETECT CHARUCO CORNERS
# --------------------------------------------------

def detect_corners(image_path):

    image = cv2.imread(image_path)

    if image is None:
        print("Image not found:", image_path)
        return {}, None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    marker_corners, marker_ids, _ = (
        cv2.aruco.detectMarkers(
            gray,
            dictionary,
            parameters=detector_params
        )
    )

    observations = {}

    if marker_ids is not None and len(marker_ids) > 0:

        count, charuco_corners, charuco_ids = (
            cv2.aruco.interpolateCornersCharuco(
                marker_corners,
                marker_ids,
                gray,
                board
            )
        )

        if (
            charuco_corners is not None
            and charuco_ids is not None
        ):
            for corner, corner_id in zip(
                charuco_corners.reshape(-1, 2),
                charuco_ids.flatten()
            ):
                observations[int(corner_id)] = corner

    # Draw detected corners for visual checking
    preview = image.copy()

    if observations:
        ids = np.array(
            list(observations.keys()),
            dtype=np.int32
        ).reshape(-1, 1)

        points = np.array(
            list(observations.values()),
            dtype=np.float32
        ).reshape(-1, 1, 2)

        cv2.aruco.drawDetectedCornersCharuco(
            preview,
            points,
            ids
        )

    return observations, preview


# --------------------------------------------------
# CHECK 10 CAMERA 1 PAIRS
# --------------------------------------------------

report = []

print("\n===== CAMERA 1 LEFT-RIGHT CORNER CHECK =====")

for i in range(1, 11):

    pair = f"pair_{i:03d}"

    left_path = os.path.join(
        DATA_DIR, pair + "_cam1_left.png"
    )

    right_path = os.path.join(
        DATA_DIR, pair + "_cam1_right.png"
    )

    left_obs, left_preview = detect_corners(left_path)
    right_obs, right_preview = detect_corners(right_path)

    common_ids = sorted(
        set(left_obs.keys()) & set(right_obs.keys())
    )

    print(
        f"{pair}: "
        f"Left={len(left_obs)}, "
        f"Right={len(right_obs)}, "
        f"Common={len(common_ids)}"
    )

    if left_preview is not None:
        cv2.imwrite(
            os.path.join(
                OUTPUT_DIR, pair + "_cam1_left_detected.png"
            ),
            left_preview
        )

    if right_preview is not None:
        cv2.imwrite(
            os.path.join(
                OUTPUT_DIR, pair + "_cam1_right_detected.png"
            ),
            right_preview
        )

    report.append({
        "pair": pair,
        "left_corners": len(left_obs),
        "right_corners": len(right_obs),
        "common_corners": len(common_ids)
    })

# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

csv_path = os.path.join(
    OUTPUT_DIR, "camera1_left_right_corner_report.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "pair",
            "left_corners",
            "right_corners",
            "common_corners"
        ]
    )

    writer.writeheader()
    writer.writerows(report)

print("\n===== SUMMARY =====")
print("Pairs checked:", len(report))
print("Total common corners:",
      sum(row["common_corners"] for row in report))

print("\nReport saved:", csv_path)
print("Detection images saved:", OUTPUT_DIR)
