import cv2
import numpy as np
import os
import csv

# ============================================================
# SETTINGS
# ============================================================

DATA_DIR = "calibration/four_camera_pairs"
OUTPUT_DIR = "calibration/camera1_to_camera2_factory"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Factory rectified LEFT-camera intrinsics
K1 = np.array([
    [723.456665, 0.0, 972.61505],
    [0.0, 723.456665, 596.51807],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

K2 = np.array([
    [723.554748, 0.0, 945.4054],
    [0.0, 723.554748, 608.3660],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

DIST = np.zeros((5, 1), dtype=np.float64)

SQUARES_X = 18
SQUARES_Y = 11
SQUARE_LENGTH = 0.021
MARKER_LENGTH = 0.015
MIN_COMMON_CORNERS = 8

# ============================================================
# CREATE CHARUCO DETECTOR
# ============================================================

print("OpenCV version:", cv2.__version__)

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_100
)

board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    SQUARE_LENGTH,
    MARKER_LENGTH,
    dictionary
)

detector = cv2.aruco.CharucoDetector(board)

board_corners = np.asarray(
    board.getChessboardCorners(),
    dtype=np.float64
)

print("ChArUco corners:", len(board_corners))

# ============================================================
# DETECT CORNERS
# ============================================================

def detect_charuco(path):
    image = cv2.imread(path)

    if image is None:
        raise FileNotFoundError(path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    corners, ids, marker_corners, marker_ids = (
        detector.detectBoard(gray)
    )

    observations = {}

    if corners is not None and ids is not None:
        for corner, corner_id in zip(
            corners.reshape(-1, 2),
            ids.flatten()
        ):
            observations[int(corner_id)] = (
                corner.astype(np.float64)
            )

    return observations, gray.shape[::-1]


# ============================================================
# CALCULATE ONE CAMERA-TO-CAMERA TRANSFORMATION PER PAIR
# ============================================================

pair_transforms = []
pair_data = []
image_size = None

print("\n===== CAMERA 1 TO CAMERA 2 CALIBRATION =====")

for i in range(1, 21):

    name = f"pair_{i:03d}"

    path1 = os.path.join(
        DATA_DIR, name + "_cam1_left.png"
    )
    path2 = os.path.join(
        DATA_DIR, name + "_cam2_left.png"
    )

    if not os.path.exists(path1) or not os.path.exists(path2):
        print(name, "MISSING IMAGE")
        continue

    obs1, size1 = detect_charuco(path1)
    obs2, size2 = detect_charuco(path2)

    if size1 != size2:
        print(name, "IMAGE SIZE MISMATCH")
        continue

    if image_size is None:
        image_size = size1

    if size1 != image_size:
        print(name, "UNEXPECTED IMAGE SIZE")
        continue

    common_ids = sorted(set(obs1) & set(obs2))

    print(
        f"{name}: C1={len(obs1)}, "
        f"C2={len(obs2)}, COMMON={len(common_ids)}"
    )

    if len(common_ids) < MIN_COMMON_CORNERS:
        print("  Skipped: too few common corners")
        continue

    obj = np.array(
        [board_corners[j] for j in common_ids],
        dtype=np.float64
    )

    img1 = np.array(
        [obs1[j] for j in common_ids],
        dtype=np.float64
    )

    img2 = np.array(
        [obs2[j] for j in common_ids],
        dtype=np.float64
    )

    ok1, rvec1, tvec1 = cv2.solvePnP(
        obj, img1, K1, DIST,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    ok2, rvec2, tvec2 = cv2.solvePnP(
        obj, img2, K2, DIST,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not ok1 or not ok2:
        print("  Skipped: solvePnP failed")
        continue

    R1, _ = cv2.Rodrigues(rvec1)
    R2, _ = cv2.Rodrigues(rvec2)

    # Board -> Camera 1
    T_C1_B = np.eye(4)
    T_C1_B[:3, :3] = R1
    T_C1_B[:3, 3] = tvec1.flatten()

    # Board -> Camera 2
    T_C2_B = np.eye(4)
    T_C2_B[:3, :3] = R2
    T_C2_B[:3, 3] = tvec2.flatten()

    # Camera 1 -> Camera 2
    T_C2_C1 = T_C2_B @ np.linalg.inv(T_C1_B)

    pair_transforms.append(T_C2_C1)

    pair_data.append({
        "pair": name,
        "object_points": obj,
        "image_points1": img1,
        "image_points2": img2,
        "T": T_C2_C1
    })


if len(pair_transforms) < 5:
    raise RuntimeError("Not enough valid pairs for calibration.")


# ============================================================
# ROBUST TRANSFORMATION AVERAGE
# ============================================================

translations = np.array([
    T[:3, 3] for T in pair_transforms
])

# Median translation reduces influence of outlier pairs.
translation_mean = np.median(translations, axis=0)

# Calculate the mean rotation using OpenCV, without SciPy.
rotation_mean = pair_transforms[0][:3, :3].copy()

for _ in range(100):
    rotation_updates = []

    for T in pair_transforms:
        relative_R = rotation_mean.T @ T[:3, :3]
        rvec, _ = cv2.Rodrigues(relative_R)
        rotation_updates.append(rvec.reshape(3))

    mean_update = np.mean(rotation_updates, axis=0)

    if np.linalg.norm(mean_update) < 1e-10:
        break

    update_R, _ = cv2.Rodrigues(mean_update)
    rotation_mean = rotation_mean @ update_R


T_C2_from_C1 = np.eye(4)
T_C2_from_C1[:3, :3] = rotation_mean
T_C2_from_C1[:3, 3] = translation_mean


# ============================================================
# VALIDATE THE AVERAGED TRANSFORMATION
# ============================================================

all_errors = []
pair_report = []

for data in pair_data:

    obj = data["object_points"]
    img1 = data["image_points1"]
    img2 = data["image_points2"]

    ok, rvec1, tvec1 = cv2.solvePnP(
        obj, img1, K1, DIST,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    R1, _ = cv2.Rodrigues(rvec1)

    # Transform board pose from Camera 1 into Camera 2.
    R2_pred = T_C2_from_C1[:3, :3] @ R1
    t2_pred = (
        T_C2_from_C1[:3, :3] @ tvec1
        + T_C2_from_C1[:3, 3].reshape(3, 1)
    )

    rvec2_pred, _ = cv2.Rodrigues(R2_pred)

    projected, _ = cv2.projectPoints(
        obj, rvec2_pred, t2_pred, K2, DIST
    )

    errors = (
        projected.reshape(-1, 2) - img2
    )

    corner_errors = np.linalg.norm(errors, axis=1)

    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mean_error = float(np.mean(corner_errors))
    median_error = float(np.median(corner_errors))
    max_error = float(np.max(corner_errors))

    all_errors.extend(errors.reshape(-1))

    pair_report.append({
        "pair": data["pair"],
        "corners": len(obj),
        "rmse_px": rmse,
        "mean_corner_error_px": mean_error,
        "median_corner_error_px": median_error,
        "max_corner_error_px": max_error
    })


overall_rmse = float(np.sqrt(np.mean(np.square(all_errors))))

print("\n========================================")
print("CAMERA 1 -> CAMERA 2 FINAL TRANSFORMATION")
print("========================================")

print("\nTransformation matrix:")
print(T_C2_from_C1)

print("\nTranslation (metres):")
print(T_C2_from_C1[:3, 3])

print("\nTranslation (millimetres):")
print(T_C2_from_C1[:3, 3] * 1000)

print("\nTranslation distance (mm):")
print(np.linalg.norm(T_C2_from_C1[:3, 3]) * 1000)

print("\nRotation matrix:")
print(T_C2_from_C1[:3, :3])

print("\nValid pairs:", len(pair_data))
print("Combined validation RMSE:", overall_rmse, "pixels")


# ============================================================
# SAVE RESULTS
# ============================================================

np.savez(
    os.path.join(OUTPUT_DIR, "camera1_to_camera2_factory.npz"),
    T_C2_from_C1=T_C2_from_C1,
    K1=K1,
    K2=K2,
    distortion1=DIST,
    distortion2=DIST,
    pair_transforms=np.array(pair_transforms),
    successful_pairs=len(pair_data),
    validation_rmse=overall_rmse
)

csv_path = os.path.join(
    OUTPUT_DIR, "pair_validation_report.csv"
)

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(pair_report[0].keys())
    )
    writer.writeheader()
    writer.writerows(pair_report)

summary_path = os.path.join(
    OUTPUT_DIR, "calibration_summary.txt"
)

with open(summary_path, "w") as f:
    f.write("CAMERA 1 TO CAMERA 2 FACTORY-INTRINSICS CALIBRATION\n\n")
    f.write(f"OpenCV version: {cv2.__version__}\n")
    f.write(f"Image size: {image_size}\n")
    f.write(f"Successful pairs: {len(pair_data)}\n")
    f.write(f"Combined validation RMSE: {overall_rmse}\n")
    f.write("Transformation (Camera 1 LEFT -> Camera 2 LEFT):\n")
    f.write(np.array2string(T_C2_from_C1))
    f.write("\n")

print("\nSaved results in:", OUTPUT_DIR)
print("Previous calibration files were not overwritten.")
