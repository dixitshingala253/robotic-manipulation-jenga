
from pathlib import Path
import cv2

# --------------------------------------------------
# 1. Dataset configuration
# --------------------------------------------------

IMAGE_DIR = Path("calibration/original_camera_position_pairs")

OUTPUT_DIR = Path("calibration/charuco_visualizations")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

parameters = aruco.DetectorParameters()

detector = aruco.CharucoDetector(
    board,
    detectorParams=parameters
)

# --------------------------------------------------
# 3. Detect and save visualizations
# --------------------------------------------------

image_files = sorted(IMAGE_DIR.glob("*.png"))

if not image_files:
    raise RuntimeError(f"No images found in {IMAGE_DIR}")

successful = 0
failed = 0

for image_path in image_files:

    image = cv2.imread(str(image_path))

    if image is None:
        print("UNREADABLE:", image_path.name)
        failed += 1
        continue

    charuco_corners, charuco_ids, marker_corners, marker_ids = (
        detector.detectBoard(image)
    )

    marker_count = 0 if marker_ids is None else len(marker_ids)
    corner_count = 0 if charuco_ids is None else len(charuco_ids)

    # Draw detected ArUco markers
    if marker_ids is not None and len(marker_ids) > 0:
        aruco.drawDetectedMarkers(
            image,
            marker_corners,
            marker_ids
        )

    # Draw detected ChArUco corners
    if charuco_ids is not None and len(charuco_ids) > 0:
        aruco.drawDetectedCornersCharuco(
            image,
            charuco_corners,
            charuco_ids
        )

    # Add detection information
    cv2.putText(
        image,
        f"Markers: {marker_count} | ChArUco corners: {corner_count}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    output_path = OUTPUT_DIR / image_path.name
    cv2.imwrite(str(output_path), image)

    successful += 1

    print(f"Saved: {output_path}")

print("\n========== SUMMARY ==========")
print("Images processed:", len(image_files))
print("Visualizations saved:", successful)
print("Failed images:", failed)
print("Output folder:", OUTPUT_DIR)
