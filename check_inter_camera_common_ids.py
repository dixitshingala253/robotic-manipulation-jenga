
from pathlib import Path
from collections import defaultdict
import csv
import re
import cv2

# --------------------------------------------------
# 1. Dataset configuration
# --------------------------------------------------

IMAGE_DIR = Path("calibration/original_camera_position_pairs")

REPORT_PATH = Path(
    "calibration/inter_camera_common_ids_report.csv"
)

# --------------------------------------------------
# 2. ChArUco board configuration
# --------------------------------------------------

aruco = cv2.aruco

dictionary = aruco.getPredefinedDictionary(
    aruco.DICT_4X4_100
)

board = aruco.CharucoBoard(
    (18, 11),
    0.021,  # Measured square size: 21 mm
    0.015,  # Measured marker size: 15 mm
    dictionary
)

parameters = aruco.DetectorParameters()

detector = aruco.CharucoDetector(
    board,
    detectorParams=parameters
)

# --------------------------------------------------
# 3. Define inter-camera comparisons
# --------------------------------------------------

comparisons = {
    "left_views": ("cam1_left", "cam2_left"),
    "right_views": ("cam1_right", "cam2_right")
}

pair_data = defaultdict(dict)

pattern = re.compile(
    r"^(pair_\d+)_(cam[12]_(?:left|right))\.png$"
)

image_files = sorted(IMAGE_DIR.glob("*.png"))

if not image_files:
    raise RuntimeError(
        f"No PNG images found in {IMAGE_DIR}"
    )

# --------------------------------------------------
# 4. Detect ChArUco IDs in all images
# --------------------------------------------------

for image_path in image_files:

    match = pattern.match(image_path.name)

    if not match:
        continue

    capture_pair = match.group(1)
    view_name = match.group(2)

    image = cv2.imread(str(image_path))

    if image is None:
        print("UNREADABLE:", image_path.name)
        continue

    corners, ids, marker_corners, marker_ids = (
        detector.detectBoard(image)
    )

    if ids is None:
        detected_ids = set()
    else:
        detected_ids = set(
            int(value) for value in ids.flatten()
        )

    pair_data[capture_pair][view_name] = detected_ids

# --------------------------------------------------
# 5. Compare Camera 1 against Camera 2
# --------------------------------------------------

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

total_comparisons = 0
successful_comparisons = 0

with REPORT_PATH.open("w", newline="") as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "capture_pair",
        "comparison",
        "cam1_corner_count",
        "cam2_corner_count",
        "common_id_count",
        "common_ids",
        "status"
    ])

    for capture_pair in sorted(pair_data):

        views = pair_data[capture_pair]

        for comparison_name, (cam1_view, cam2_view) in comparisons.items():

            if cam1_view not in views or cam2_view not in views:

                print(
                    f"{capture_pair} | {comparison_name}: "
                    "Missing camera view"
                )
                continue

            cam1_ids = views[cam1_view]
            cam2_ids = views[cam2_view]

            common_ids = sorted(cam1_ids & cam2_ids)

            if len(common_ids) >= 8:
                status = "OK"
                successful_comparisons += 1
            else:
                status = "LOW_COMMON_IDS"

            total_comparisons += 1

            writer.writerow([
                capture_pair,
                comparison_name,
                len(cam1_ids),
                len(cam2_ids),
                len(common_ids),
                ";".join(map(str, common_ids)),
                status
            ])

            print(
                f"{capture_pair} | {comparison_name}: "
                f"Cam1={len(cam1_ids)}, "
                f"Cam2={len(cam2_ids)}, "
                f"Common={len(common_ids)}, "
                f"Status={status}"
            )

# --------------------------------------------------
# 6. Final summary
# --------------------------------------------------

print("\n========== FINAL SUMMARY ==========")
print("Total comparisons:", total_comparisons)
print("Comparisons with at least 8 common IDs:", successful_comparisons)
print(
    "Comparisons with fewer than 8 common IDs:",
    total_comparisons - successful_comparisons
)
print("CSV report saved to:", REPORT_PATH)
