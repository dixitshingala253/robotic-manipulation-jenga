
from pathlib import Path
import csv
import cv2

# --------------------------------------------------
# 1. Dataset and report paths
# --------------------------------------------------

IMAGE_DIR = Path("calibration/original_camera_position_pairs")
REPORT_PATH = Path("calibration/original_camera_position_review.csv")

# --------------------------------------------------
# 2. ChArUco board configuration
# --------------------------------------------------

aruco = cv2.aruco

dictionary = aruco.getPredefinedDictionary(
    aruco.DICT_4X4_100
)

board = aruco.CharucoBoard(
    (18, 11),
    0.021,
    0.015,
    dictionary
)

detector_parameters = aruco.DetectorParameters()

charuco_detector = aruco.CharucoDetector(
    board,
    detectorParams=detector_parameters
)

# --------------------------------------------------
# 3. Detect the board in every image
# --------------------------------------------------

image_files = sorted(IMAGE_DIR.glob("*.png"))

if not image_files:
    raise RuntimeError(f"No PNG images found in: {IMAGE_DIR}")

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

total_images = 0
successful_images = 0
unreadable_images = 0
total_markers = 0
total_charuco_corners = 0

with REPORT_PATH.open("w", newline="") as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "filename",
        "width",
        "height",
        "markers_detected",
        "charuco_corners_detected",
        "status"
    ])

    for image_path in image_files:

        total_images += 1

        image = cv2.imread(str(image_path))

        if image is None:
            unreadable_images += 1

            writer.writerow([
                image_path.name, "", "", "", "", "UNREADABLE"
            ])
            continue

        height, width = image.shape[:2]

        charuco_corners, charuco_ids, marker_corners, marker_ids = (
            charuco_detector.detectBoard(image)
        )

        marker_count = (
            0 if marker_ids is None else len(marker_ids)
        )

        charuco_count = (
            0 if charuco_ids is None else len(charuco_ids)
        )

        total_markers += marker_count
        total_charuco_corners += charuco_count

        if charuco_count >= 8:
            status = "OK"
            successful_images += 1
        else:
            status = "LOW_CORNERS"

        writer.writerow([
            image_path.name,
            width,
            height,
            marker_count,
            charuco_count,
            status
        ])

        print(
            f"{image_path.name}: "
            f"markers={marker_count}, "
            f"ChArUco corners={charuco_count}, "
            f"status={status}"
        )

# --------------------------------------------------
# 4. Print final summary
# --------------------------------------------------

print("\n========== FINAL SUMMARY ==========")
print("Total images:", total_images)
print("Images with at least 8 ChArUco corners:", successful_images)
print("Images with fewer than 8 corners:", total_images - successful_images - unreadable_images)
print("Unreadable images:", unreadable_images)
print("Total detected markers:", total_markers)
print("Total detected ChArUco corners:", total_charuco_corners)
print("CSV report saved to:", REPORT_PATH)

