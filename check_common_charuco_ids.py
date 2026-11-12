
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
    "calibration/common_charuco_ids_report.csv"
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
# 3. Expected four camera views
# --------------------------------------------------

expected_views = [
    "cam1_left",
    "cam1_right",
    "cam2_left",
    "cam2_right"
]

# Store detected IDs for each pair and camera view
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
# 4. Detect ChArUco IDs in every image
# --------------------------------------------------

for image_path in image_files:

    match = pattern.match(image_path.name)

    if not match:
        print("Skipping unexpected filename:", image_path.name)
        continue

    pair_name = match.group(1)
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

    pair_data[pair_name][view_name] = detected_ids

    print(
        f"{image_path.name}: "
        f"{len(detected_ids)} corners detected"
    )

# --------------------------------------------------
# 5. Find IDs common to all four views
# --------------------------------------------------

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

total_pairs = 0
complete_pairs = 0
successful_pairs = 0

with REPORT_PATH.open("w", newline="") as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "pair",
        "cam1_left_count",
        "cam1_right_count",
        "cam2_left_count",
        "cam2_right_count",
        "common_all_four",
        "common_ids",
        "status"
    ])

    for pair_name in sorted(pair_data):

        total_pairs += 1
        views = pair_data[pair_name]

        missing_views = [
            view for view in expected_views
            if view not in views
        ]

        if missing_views:

            print(
                f"\n{pair_name}: Missing views: "
                f"{missing_views}"
            )

            writer.writerow([
                pair_name,
                *(len(views.get(v, set())) for v in expected_views),
                0,
                "",
                "INCOMPLETE"
            ])

            continue

        complete_pairs += 1

        common_ids = set.intersection(
            *(views[view] for view in expected_views)
        )

        common_ids = sorted(common_ids)

        if len(common_ids) >= 8:
            status = "OK"
            successful_pairs += 1
        else:
            status = "LOW_COMMON_IDS"

        writer.writerow([
            pair_name,
            *(len(views[v]) for v in expected_views),
            len(common_ids),
            ";".join(map(str, common_ids)),
            status
        ])

        print(
            f"\n{pair_name}: "
            f"Common IDs across all four views = "
            f"{len(common_ids)} | {status}"
        )

# --------------------------------------------------
# 6. Final summary
# --------------------------------------------------

print("\n========== FINAL SUMMARY ==========")
print("Total pairs found:", total_pairs)
print("Complete four-view pairs:", complete_pairs)
print("Pairs with at least 8 common IDs:", successful_pairs)
print(
    "Pairs with fewer than 8 common IDs:",
    complete_pairs - successful_pairs
)
print("CSV report saved to:", REPORT_PATH)
