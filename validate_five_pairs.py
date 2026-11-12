import cv2
import numpy as np
import os
import csv

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

DATA_DIR = "calibration/validation_pairs"
CALIBRATION_FILE = "calibration/joint_relative_calibration.npz"

OUTPUT_CSV = "calibration/five_pair_validation_results.csv"

TEST_PAIRS = [f"pair_{i:03d}" for i in range(1, 6)]

SQUARES_X = 18
SQUARES_Y = 11
SQUARE_LENGTH = 0.021
MARKER_LENGTH = 0.015

MIN_COMMON_CORNERS = 8

# --------------------------------------------------
# LOAD EXISTING CALIBRATION
# --------------------------------------------------

if not os.path.exists(CALIBRATION_FILE):
    raise FileNotFoundError(CALIBRATION_FILE)

calibration = np.load(CALIBRATION_FILE)

T21 = calibration["T_C2_from_C1"]
K1 = calibration["K1"]
K2 = calibration["K2"]
DIST1 = calibration["distortion1"]
DIST2 = calibration["distortion2"]

R21 = T21[:3, :3]
t21 = T21[:3, 3].reshape(3, 1)

print("\n===== EXISTING CALIBRATION LOADED =====")
print("Transformation: Camera 1 -> Camera 2")
print(T21)
print("Original training RMSE:", float(calibration["rmse"]), "px")
print("Training pairs:", int(calibration["successful_pairs"]))
print("Optimizer successful:", bool(calibration["optimizer_success"]))

# --------------------------------------------------
# CREATE CHARUCO BOARD (OPENCV 4.10 API)
# --------------------------------------------------

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_100
)

board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    SQUARE_LENGTH,
    MARKER_LENGTH,
    dictionary
)

board_corners = np.asarray(
    board.getChessboardCorners(),
    dtype=np.float64
)

detector_parameters = cv2.aruco.DetectorParameters()

# --------------------------------------------------
# DETECT CHARUCO CORNERS
# --------------------------------------------------

def detect_charuco(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise RuntimeError("Cannot read image: " + image_path)

    if image.shape[1] != 1920 or image.shape[0] != 1200:
        raise RuntimeError(
            f"Unexpected image size in {image_path}: {image.shape}"
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(
        gray,
        dictionary,
        parameters=detector_parameters
    )

    if marker_ids is None:
        return {}

    count, corners, ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners,
        marker_ids,
        gray,
        board
    )

    if ids is None or corners is None:
        return {}

    observations = {}

    for i, corner_id in enumerate(ids.flatten()):
        observations[int(corner_id)] = corners[i, 0].astype(np.float64)

    return observations

# --------------------------------------------------
# VALIDATE ONE PAIR
# --------------------------------------------------

def validate_pair(pair_name):

    path1 = os.path.join(
        DATA_DIR, pair_name + "_cam1_left.png"
    )

    path2 = os.path.join(
        DATA_DIR, pair_name + "_cam2_left.png"
    )

    if not os.path.exists(path1) or not os.path.exists(path2):
        raise FileNotFoundError(
            f"Missing image for {pair_name}"
        )

    obs1 = detect_charuco(path1)
    obs2 = detect_charuco(path2)

    common_ids = sorted(set(obs1) & set(obs2))

    if len(common_ids) < MIN_COMMON_CORNERS:
        raise RuntimeError(
            f"{pair_name}: only {len(common_ids)} common corners"
        )

    object_points = np.array(
        [board_corners[i] for i in common_ids],
        dtype=np.float64
    )

    image_points1 = np.array(
        [obs1[i] for i in common_ids],
        dtype=np.float64
    )

    image_points2 = np.array(
        [obs2[i] for i in common_ids],
        dtype=np.float64
    )

    # Estimate board pose independently from Camera 1
    success, rvec1, tvec1 = cv2.solvePnP(
        object_points,
        image_points1,
        K1,
        DIST1,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        raise RuntimeError(f"solvePnP failed for {pair_name}")

    # Transform board pose into Camera 2
    R1B, _ = cv2.Rodrigues(rvec1)

    R2B = R21 @ R1B
    t2B = R21 @ tvec1 + t21

    rvec2, _ = cv2.Rodrigues(R2B)

    # Project predicted board corners into Camera 2
    projected2, _ = cv2.projectPoints(
        object_points,
        rvec2,
        t2B,
        K2,
        DIST2
    )

    projected2 = projected2.reshape(-1, 2)

    errors = projected2 - image_points2
    corner_errors = np.linalg.norm(errors, axis=1)

    rmse = np.sqrt(np.mean(errors ** 2))

    return {
        "pair": pair_name,
        "corners": len(common_ids),
        "rmse": float(rmse),
        "mean": float(np.mean(corner_errors)),
        "median": float(np.median(corner_errors)),
        "maximum": float(np.max(corner_errors))
    }

# --------------------------------------------------
# RUN INDEPENDENT VALIDATION
# --------------------------------------------------

print("\n===== FIVE-PAIR INDEPENDENT VALIDATION =====")

results = []

for pair_name in TEST_PAIRS:

    result = validate_pair(pair_name)
    results.append(result)

    print(f"\n{result['pair']}")
    print("Common corners:", result["corners"])
    print("RMSE:", round(result["rmse"], 4), "px")
    print("Mean error:", round(result["mean"], 4), "px")
    print("Median error:", round(result["median"], 4), "px")
    print("Maximum error:", round(result["maximum"], 4), "px")

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

overall_rmse = np.sqrt(
    np.mean([r["rmse"] ** 2 for r in results])
)

average_rmse = np.mean([r["rmse"] for r in results])
total_corners = sum(r["corners"] for r in results)

print("\n===== FINAL VALIDATION SUMMARY =====")
print("Successful pairs:", len(results), "/", len(TEST_PAIRS))
print("Total common corners:", total_corners)
print("Average pair RMSE:", round(float(average_rmse), 4), "px")
print("Overall RMSE:", round(float(overall_rmse), 4), "px")

# --------------------------------------------------
# SAVE SEPARATE REPORT
# --------------------------------------------------

with open(OUTPUT_CSV, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "pair", "corners", "rmse",
            "mean", "median", "maximum"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\nResults saved to:", OUTPUT_CSV)
print("Existing calibration file was not modified.")
print("===== VALIDATION FINISHED =====")
