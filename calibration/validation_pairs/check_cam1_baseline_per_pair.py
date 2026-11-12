
import cv2
import numpy as np
import os
import csv

# ==================================================
# SETTINGS
# ==================================================

DATA_DIR = (
    "/Users/dixitshingala/Desktop/Project/Code/"
    "New Project/jenga_perception/calibration/camera_swapped_pairs"
)

CALIBRATION_FILE = os.path.join(
    DATA_DIR,
    "cam1_stereo_results",
    "camera1_swapped_stereo.npz"
)

OUTPUT_DIR = os.path.join(
    DATA_DIR,
    "cam1_per_pair_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

SQUARES_X = 18
SQUARES_Y = 11
SQUARE_LENGTH = 0.021
MARKER_LENGTH = 0.015

OFFICIAL_BASELINE_MM = 120.0

# ==================================================
# LOAD PREVIOUS INTRINSIC CALIBRATION
# ==================================================

calibration = np.load(CALIBRATION_FILE)

K_left = calibration["K_left"]
D_left = calibration["D_left"]

K_right = calibration["K_right"]
D_right = calibration["D_right"]

print("Loaded Camera 1 intrinsic parameters.")

# ==================================================
# CREATE CHARUCO BOARD
# ==================================================

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_100
)

board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    SQUARE_LENGTH,
    MARKER_LENGTH,
    dictionary
)

board_points = board.getChessboardCorners()

detector_params = cv2.aruco.DetectorParameters()

# ==================================================
# DETECT CHARUCO CORNERS
# ==================================================

def detect_charuco(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(image_path)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    marker_corners, marker_ids, _ = (
        cv2.aruco.detectMarkers(
            gray,
            dictionary,
            parameters=detector_params
        )
    )

    observations = {}

    if marker_ids is not None and len(marker_ids) > 0:

        count, corners, ids = (
            cv2.aruco.interpolateCornersCharuco(
                marker_corners,
                marker_ids,
                gray,
                board
            )
        )

        if corners is not None and ids is not None:

            for point, corner_id in zip(
                corners.reshape(-1, 2),
                ids.flatten()
            ):
                observations[int(corner_id)] = point

    return observations


# ==================================================
# CALCULATE REPROJECTION ERROR
# ==================================================

def calculate_reprojection_error(
    object_points,
    image_points,
    rvec,
    tvec,
    camera_matrix,
    distortion
):

    projected, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        camera_matrix,
        distortion
    )

    projected = projected.reshape(-1, 2)

    errors = np.linalg.norm(
        image_points - projected,
        axis=1
    )

    return float(np.sqrt(np.mean(errors ** 2)))


# ==================================================
# PROCESS EACH IMAGE PAIR SEPARATELY
# ==================================================

results = []

print("\n======================================")
print("CAMERA 1 PER-PAIR BASELINE ANALYSIS")
print("======================================")

for i in range(1, 11):

    pair = f"pair_{i:03d}"

    left_path = os.path.join(
        DATA_DIR,
        pair + "_cam1_left.png"
    )

    right_path = os.path.join(
        DATA_DIR,
        pair + "_cam1_right.png"
    )

    left_obs = detect_charuco(left_path)
    right_obs = detect_charuco(right_path)

    common_ids = sorted(
        set(left_obs.keys()) & set(right_obs.keys())
    )

    if len(common_ids) < 20:
        print(pair, "SKIPPED: not enough common corners")
        continue

    object_points = np.array(
        [board_points[j] for j in common_ids],
        dtype=np.float32
    )

    image_points_left = np.array(
        [left_obs[j] for j in common_ids],
        dtype=np.float32
    )

    image_points_right = np.array(
        [right_obs[j] for j in common_ids],
        dtype=np.float32
    )

    # ----------------------------------------------
    # Estimate board pose in LEFT camera
    # ----------------------------------------------

    success_left, rvec_left, tvec_left = cv2.solvePnP(
        object_points,
        image_points_left,
        K_left,
        D_left,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    # ----------------------------------------------
    # Estimate board pose in RIGHT camera
    # ----------------------------------------------

    success_right, rvec_right, tvec_right = cv2.solvePnP(
        object_points,
        image_points_right,
        K_right,
        D_right,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success_left or not success_right:
        print(pair, "SKIPPED: solvePnP failed")
        continue

    # Convert rotation vectors into matrices
    R_left, _ = cv2.Rodrigues(rvec_left)
    R_right, _ = cv2.Rodrigues(rvec_right)

    # ----------------------------------------------
    # Calculate LEFT camera -> RIGHT camera
    # ----------------------------------------------

    R_relative = R_right @ R_left.T

    t_relative = (
        tvec_right -
        R_relative @ tvec_left
    )

    baseline_mm = (
        np.linalg.norm(t_relative) * 1000.0
    )

    # ----------------------------------------------
    # Reprojection errors for each camera
    # ----------------------------------------------

    error_left = calculate_reprojection_error(
        object_points,
        image_points_left,
        rvec_left,
        tvec_left,
        K_left,
        D_left
    )

    error_right = calculate_reprojection_error(
        object_points,
        image_points_right,
        rvec_right,
        tvec_right,
        K_right,
        D_right
    )

    difference_mm = (
        baseline_mm - OFFICIAL_BASELINE_MM
    )

    results.append({
        "pair": pair,
        "common_corners": len(common_ids),
        "left_reprojection_RMSE_px": error_left,
        "right_reprojection_RMSE_px": error_right,
        "translation_x_mm": float(t_relative[0, 0] * 1000),
        "translation_y_mm": float(t_relative[1, 0] * 1000),
        "translation_z_mm": float(t_relative[2, 0] * 1000),
        "baseline_mm": float(baseline_mm),
        "difference_from_120_mm": float(difference_mm)
    })

    print(
        f"{pair}: "
        f"corners={len(common_ids)}, "
        f"baseline={baseline_mm:.2f} mm, "
        f"LEFT error={error_left:.3f}px, "
        f"RIGHT error={error_right:.3f}px"
    )


# ==================================================
# SAVE CSV REPORT
# ==================================================

if not results:
    raise RuntimeError("No pairs were successfully processed.")

csv_path = os.path.join(
    OUTPUT_DIR,
    "camera1_per_pair_baseline_report.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


# ==================================================
# SUMMARY STATISTICS
# ==================================================

baselines = np.array([
    row["baseline_mm"] for row in results
])

mean_baseline = float(np.mean(baselines))
median_baseline = float(np.median(baselines))
std_baseline = float(np.std(baselines, ddof=1)) if len(baselines) > 1 else 0.0

minimum_baseline = float(np.min(baselines))
maximum_baseline = float(np.max(baselines))

print("\n======================================")
print("FINAL PER-PAIR SUMMARY")
print("======================================")

print("Successful pairs:", len(results))
print(f"Mean baseline:   {mean_baseline:.2f} mm")
print(f"Median baseline: {median_baseline:.2f} mm")
print(f"Std deviation:   {std_baseline:.2f} mm")
print(f"Minimum:         {minimum_baseline:.2f} mm")
print(f"Maximum:         {maximum_baseline:.2f} mm")
print(f"Official value:  {OFFICIAL_BASELINE_MM:.2f} mm")
print(
    f"Mean difference: "
    f"{mean_baseline - OFFICIAL_BASELINE_MM:.2f} mm"
)

summary_path = os.path.join(
    OUTPUT_DIR,
    "camera1_per_pair_summary.txt"
)

with open(summary_path, "w") as file:

    file.write("CAMERA 1 PER-PAIR BASELINE ANALYSIS\n\n")
    file.write(f"Successful pairs: {len(results)}\n")
    file.write(f"Mean baseline: {mean_baseline:.4f} mm\n")
    file.write(f"Median baseline: {median_baseline:.4f} mm\n")
    file.write(f"Standard deviation: {std_baseline:.4f} mm\n")
    file.write(f"Minimum: {minimum_baseline:.4f} mm\n")
    file.write(f"Maximum: {maximum_baseline:.4f} mm\n")
    file.write(f"Official baseline: {OFFICIAL_BASELINE_MM:.4f} mm\n")

print("\nReports saved in:")
print(OUTPUT_DIR)
