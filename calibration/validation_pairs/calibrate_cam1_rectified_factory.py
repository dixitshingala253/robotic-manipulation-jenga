import cv2
import numpy as np
import os
import csv

# ============================================================
# 1. SETTINGS
# ============================================================

DATA_DIR = "calibration/camera_swapped_pairs"

OUTPUT_DIR = os.path.join(
    DATA_DIR,
    "cam1_stereo_results_opencv5_factory"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

SQUARES_X = 18
SQUARES_Y = 11
SQUARE_LENGTH = 0.021
MARKER_LENGTH = 0.015

MIN_COMMON_CORNERS = 8

# Camera 1 factory RECTIFIED intrinsics from ZED SDK
FX = 723.456665
FY = 723.456665
CX = 972.61505
CY = 596.51807

FACTORY_BASELINE_MM = 120.232040

# ============================================================
# 2. CREATE CHARUCO BOARD AND DETECTOR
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

charuco_detector = cv2.aruco.CharucoDetector(board)

board_corners = np.asarray(
    board.getChessboardCorners(),
    dtype=np.float32
)

print("ChArUco board corners:", len(board_corners))

# ============================================================
# 3. FACTORY CAMERA MATRICES
# ============================================================

K_left = np.array([
    [FX, 0.0, CX],
    [0.0, FY, CY],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

K_right = K_left.copy()

# ZED LEFT and RIGHT images are rectified.
# Therefore, use zero distortion.
D_left = np.zeros((5, 1), dtype=np.float64)
D_right = np.zeros((5, 1), dtype=np.float64)

# ============================================================
# 4. CHARUCO DETECTION
# ============================================================

def detect_charuco(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(image_path)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    charuco_corners, charuco_ids, marker_corners, marker_ids = (
        charuco_detector.detectBoard(gray)
    )

    observations = {}

    if charuco_corners is not None and charuco_ids is not None:

        for corner, corner_id in zip(
            charuco_corners.reshape(-1, 2),
            charuco_ids.flatten()
        ):
            observations[int(corner_id)] = (
                corner.astype(np.float32)
            )

    return observations, gray.shape[::-1]


# ============================================================
# 5. LOAD THE EXISTING 10 CAMERA 1 PAIRS
# ============================================================

object_points = []
image_points_left = []
image_points_right = []

pair_report = []
image_size = None

print("\n===== CAMERA 1 RECTIFIED STEREO CALIBRATION =====")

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

    left_obs, size_left = detect_charuco(left_path)
    right_obs, size_right = detect_charuco(right_path)

    if size_left != size_right:
        raise RuntimeError(f"{pair}: image size mismatch")

    if image_size is None:
        image_size = size_left

    if size_left != image_size:
        raise RuntimeError(f"{pair}: unexpected image dimensions")

    common_ids = sorted(
        set(left_obs.keys()) & set(right_obs.keys())
    )

    print(
        f"{pair}: LEFT={len(left_obs)}, "
        f"RIGHT={len(right_obs)}, "
        f"COMMON={len(common_ids)}"
    )

    if len(common_ids) < MIN_COMMON_CORNERS:
        print("  Skipped: not enough common corners")
        continue

    obj = np.array(
        [board_corners[j] for j in common_ids],
        dtype=np.float32
    ).reshape(-1, 1, 3)

    img_left = np.array(
        [left_obs[j] for j in common_ids],
        dtype=np.float32
    ).reshape(-1, 1, 2)

    img_right = np.array(
        [right_obs[j] for j in common_ids],
        dtype=np.float32
    ).reshape(-1, 1, 2)

    object_points.append(obj)
    image_points_left.append(img_left)
    image_points_right.append(img_right)

    pair_report.append({
        "pair": pair,
        "left_corners": len(left_obs),
        "right_corners": len(right_obs),
        "common_corners": len(common_ids)
    })


# ============================================================
# 6. CHECK DATA
# ============================================================

print("\n===== DATA SUMMARY =====")
print("Image size:", image_size)
print("Successful stereo pairs:", len(object_points))

if image_size is None or len(object_points) < 5:
    raise RuntimeError("Not enough valid pairs for stereo calibration")


# ============================================================
# 7. STEREO CALIBRATION WITH FACTORY INTRINSICS
# ============================================================

print("\n===== STEREO CALIBRATION =====")
print("Using factory rectified intrinsics")
print("Using zero distortion")
print("Fixing both camera matrices")

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    100,
    1e-6
)

(
    stereo_rms,
    K_left_result,
    D_left_result,
    K_right_result,
    D_right_result,
    R,
    T,
    E,
    F
) = cv2.stereoCalibrate(
    object_points,
    image_points_left,
    image_points_right,
    K_left.copy(),
    D_left.copy(),
    K_right.copy(),
    D_right.copy(),
    image_size,
    criteria=criteria,
    flags=cv2.CALIB_FIX_INTRINSIC
)

baseline_mm = float(np.linalg.norm(T) * 1000.0)
difference_mm = baseline_mm - FACTORY_BASELINE_MM

print("\nStereo RMS:", stereo_rms)

print("\nRotation matrix:")
print(R)

print("\nTranslation (metres):")
print(T.flatten())

print("\nTranslation (millimetres):")
print(T.flatten() * 1000.0)

print("\nCalculated baseline (mm):", baseline_mm)
print("Factory baseline (mm):", FACTORY_BASELINE_MM)
print("Difference (mm):", difference_mm)


# ============================================================
# 8. SAVE RESULTS
# ============================================================

T_4x4 = np.eye(4)
T_4x4[:3, :3] = R
T_4x4[:3, 3] = T.flatten()

np.savez(
    os.path.join(
        OUTPUT_DIR,
        "camera1_rectified_factory_stereo.npz"
    ),
    K_left=K_left_result,
    D_left=D_left_result,
    K_right=K_right_result,
    D_right=D_right_result,
    R=R,
    T=T,
    T_4x4=T_4x4,
    baseline_mm=baseline_mm,
    factory_baseline_mm=FACTORY_BASELINE_MM,
    baseline_difference_mm=difference_mm,
    stereo_rms=stereo_rms,
    successful_pairs=len(object_points)
)

csv_path = os.path.join(
    OUTPUT_DIR,
    "camera1_rectified_factory_pair_report.csv"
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
    writer.writerows(pair_report)

summary_path = os.path.join(
    OUTPUT_DIR,
    "camera1_rectified_factory_summary.txt"
)

with open(summary_path, "w") as file:
    file.write("CAMERA 1 RECTIFIED FACTORY STEREO CALIBRATION\n\n")
    file.write(f"OpenCV version: {cv2.__version__}\n")
    file.write(f"Image size: {image_size}\n")
    file.write(f"Successful stereo pairs: {len(object_points)}\n")
    file.write("Intrinsics: ZED factory rectified values\n")
    file.write("Distortion: zero\n")
    file.write(f"Stereo RMS: {stereo_rms}\n")
    file.write(f"Translation (mm): {T.flatten() * 1000.0}\n")
    file.write(f"Calculated baseline (mm): {baseline_mm}\n")
    file.write(f"Factory baseline (mm): {FACTORY_BASELINE_MM}\n")
    file.write(f"Difference (mm): {difference_mm}\n")

print("\n===== CALIBRATION FINISHED =====")
print("Results saved in:", OUTPUT_DIR)
print("Previous calibration results were not overwritten.")
