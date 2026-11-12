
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
    "calibration/stereo_common_ids_report.csv"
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
# 3. Define stereo camera pairs
# --------------------------------------------------

stereo_pairs = {
    "cam1_stereo": ("cam1_left", "cam1_right"),
    "cam2_stereo": ("cam2_left", "cam2_right")
}

pair_data = defaultdict(dict)

pattern = re.compile(
    r"^(pair_\d+)_(cam[12]_(?:left|right))\.png$"
)

image_files = sorted(IMAGE_DIR.glob("*.png"))

if not image_files:
    raise RuntimeError(f"No PNG files found in {IMAGE_DIR}")

# --------------------------------------------------
# 4. Detect ChArUco IDs in every image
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
# 5. Compare left and right views separately
# --------------------------------------------------

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

total_results = 0
successful_results = 0

with REPORT_PATH.open("w", newline="") as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "capture_pair",
        "stereo_pair",
        "left_corner_count",
        "right_corner_count",
        "common_id_count",
        "common_ids",
        "status"
    ])

    for capture_pair in sorted(pair_data):

        views = pair_data[capture_pair]

        for stereo_name, (left_view, right_view) in stereo_pairs.items():

            if left_view not in views or right_view not in views:
                print(
                    f"{capture_pair} {stereo_name}: "
                    "Missing camera view"
                )
                continue

            left_ids = views[left_view]
            right_ids = views[right_view]

            common_ids = sorted(left_ids & right_ids)

            if len(common_ids) >= 8:
                status = "OK"
                successful_results += 1
            else:
                status = "LOW_COMMON_IDS"

            total_results += 1

            writer.writerow([
                capture_pair,
                stereo_name,
                len(left_ids),
                len(right_ids),
                len(common_ids),
                ";".join(map(str, common_ids)),
                status
            ])

            print(
                f"{capture_pair} | {stereo_name}: "
                f"left={len(left_ids)}, "
                f"right={len(right_ids)}, "
                f"common={len(common_ids)}, "
                f"status={status}"
            )

# --------------------------------------------------
# 6. Final summary
# --------------------------------------------------

print("\n========== FINAL SUMMARY ==========")
print("Stereo comparisons:", total_results)
print("Comparisons with at least 8 common IDs:", successful_results)
print("Comparisons with fewer than 8 common IDs:", total_results - successful_results)
print("CSV report saved to:", REPORT_PATH)
