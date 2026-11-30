import cv2
import numpy as np
import os
import csv

# ============================================================
# SETTINGS
# ============================================================

DATA_DIR = "calibration/four_camera_pairs"
OUTPUT_DIR = "calibration/camera1_to_camera2_stereo_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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

D1 = np.zeros((5, 1), dtype=np.float64)
D2 = np.zeros((5, 1), dtype=np.float64)

# Spread the test pairs across the dataset.
TEST_IDS = {3, 6, 9, 12, 15}
TRAIN_IDS = [i for i in range(1, 21) if i not in TEST_IDS]

SQUARES_X = 18
SQUARES_Y = 11
SQUARE_LENGTH = 0.021
MARKER_LENGTH = 0.015

# ============================================================
# CHARUCO DETECTOR
# ============================================================

print("OpenCV:", cv2.__version__)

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

board_points = np.asarray(
    board.getChessboardCorners(), dtype=np.float64
)

def detect(path):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = detector.detectBoard(gray)

    observations = {}
    if corners is not None and ids is not None:
        for point, corner_id in zip(
            corners.reshape(-1, 2), ids.flatten()
        ):
            observations[int(corner_id)] = point.astype(np.float64)

    return observations, gray.shape[::-1]

# ============================================================
# LOAD ALL PAIRS
# ============================================================

training_objects = []
training_img1 = []
training_img2 = []
test_data = []
image_size = None

print("\n===== DETECTING CORRESPONDENCES =====")

for i in range(1, 21):
    name = f"pair_{i:03d}"

    path1 = os.path.join(DATA_DIR, name + "_cam1_left.png")
    path2 = os.path.join(DATA_DIR, name + "_cam2_left.png")

    obs1, size1 = detect(path1)
    obs2, size2 = detect(path2)

    if size1 != size2:
        raise RuntimeError(f"{name}: image size mismatch")

    if image_size is None:
        image_size = size1

    if size1 != image_size:
        raise RuntimeError(f"{name}: unexpected image size")

    common = sorted(set(obs1) & set(obs2))

    print(
        f"{name}: C1={len(obs1)}, C2={len(obs2)}, "
        f"COMMON={len(common)}"
    )

    if len(common) < 8:
        print("  SKIPPED: too few common corners")
        continue

    obj = np.asarray(
        [board_points[j] for j in common],
        dtype=np.float32
    ).reshape(-1, 1, 3)

    img1 = np.asarray(
        [obs1[j] for j in common],
        dtype=np.float32
    ).reshape(-1, 1, 2)

    img2 = np.asarray(
        [obs2[j] for j in common],
        dtype=np.float32
    ).reshape(-1, 1, 2)

    if i in TEST_IDS:
        test_data.append((name, obj, img1, img2))
    else:
        training_objects.append(obj)
        training_img1.append(img1)
        training_img2.append(img2)

if len(training_objects) < 10 or len(test_data) < 3:
    raise RuntimeError("Not enough valid training or test pairs.")

print("\nTraining pairs:", len(training_objects))
print("Testing pairs:", len(test_data))
print("Image size:", image_size)

# ============================================================
# JOINT STEREO CALIBRATION WITH FIXED INTRINSICS
# ============================================================

print("\n===== JOINT STEREO CALIBRATION =====")

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    200,
    1e-8
)

rms, K1_out, D1_out, K2_out, D2_out, R, T, E, F = (
    cv2.stereoCalibrate(
        training_objects,
        training_img1,
        training_img2,
        K1.copy(),
        D1.copy(),
        K2.copy(),
        D2.copy(),
        image_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC
    )
)

T_C2_from_C1 = np.eye(4)
T_C2_from_C1[:3, :3] = R
T_C2_from_C1[:3, 3] = T.reshape(3)

print("\n===== CAMERA 1 LEFT -> CAMERA 2 LEFT =====")
print("Training stereo RMS:", rms)
print("\nRotation:")
print(R)
print("\nTranslation (metres):", T.reshape(3))
print("\nTranslation (mm):", T.reshape(3) * 1000)
print("Translation distance (mm):", np.linalg.norm(T) * 1000)
print("\nTransformation:")
print(T_C2_from_C1)

# ============================================================
# INDEPENDENT TEST ON HELD-OUT PAIRS
# ============================================================

print("\n===== INDEPENDENT TEST RESULTS =====")

rows = []
all_squared_errors = []
all_corner_errors = []

for name, obj, img1, img2 in test_data:
    ok, rvec1, tvec1 = cv2.solvePnP(
        obj, img1, K1, D1,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not ok:
        print(name, "PnP failed")
        continue

    R1, _ = cv2.Rodrigues(rvec1)

    R2_pred = R @ R1
    t2_pred = R @ tvec1 + T.reshape(3, 1)
    rvec2_pred, _ = cv2.Rodrigues(R2_pred)

    projected, _ = cv2.projectPoints(
        obj, rvec2_pred, t2_pred, K2, D2
    )

    errors = projected.reshape(-1, 2) - img2.reshape(-1, 2)
    corner_errors = np.linalg.norm(errors, axis=1)

    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mean_error = float(np.mean(corner_errors))
    median_error = float(np.median(corner_errors))
    max_error = float(np.max(corner_errors))

    all_squared_errors.extend(errors.reshape(-1) ** 2)
    all_corner_errors.extend(corner_errors)

    rows.append([
        name, len(obj), rmse, mean_error,
        median_error, max_error
    ])

    print(
        f"{name}: corners={len(obj)}, RMSE={rmse:.4f}px, "
        f"mean={mean_error:.4f}px, "
        f"median={median_error:.4f}px, max={max_error:.4f}px"
    )

if not rows:
    raise RuntimeError("No test pairs could be validated.")

test_rmse = float(np.sqrt(np.mean(all_squared_errors)))

print("\n===== FINAL SUMMARY =====")
print("Training stereo RMS:", rms)
print("Successful test pairs:", len(rows))
print("Independent test RMSE:", test_rmse)

# ============================================================
# SAVE RESULTS
# ============================================================

np.savez(
    os.path.join(OUTPUT_DIR, "camera1_to_camera2_stereo_v2.npz"),
    T_C2_from_C1=T_C2_from_C1,
    K1=K1,
    K2=K2,
    D1=D1,
    D2=D2,
    R=R,
    T=T,
    training_rmse=rms,
    test_rmse=test_rmse,
    training_pairs=np.array(TRAIN_IDS),
    testing_pairs=np.array([int(row[0][-3:]) for row in rows])
)

csv_path = os.path.join(OUTPUT_DIR, "test_validation_report.csv")

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "pair", "corners", "rmse_px", "mean_error_px",
        "median_error_px", "max_error_px"
    ])
    writer.writerows(rows)

with open(
    os.path.join(OUTPUT_DIR, "calibration_summary.txt"), "w"
) as f:
    f.write("CAMERA 1 TO CAMERA 2 JOINT STEREO CALIBRATION\n")
    f.write(f"OpenCV: {cv2.__version__}\n")
    f.write(f"Image size: {image_size}\n")
    f.write(f"Training stereo RMS: {rms}\n")
    f.write(f"Independent test RMSE: {test_rmse}\n")
    f.write(f"Transformation:\n{T_C2_from_C1}\n")

print("\nResults saved in:", OUTPUT_DIR)
print("Previous calibration files were not overwritten.")
