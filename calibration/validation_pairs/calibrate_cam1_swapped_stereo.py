
import cv2
import numpy as np
import os
import csv

# ==================================================
# 1. SETTINGS
# ==================================================

DATA_DIR = (
    "/Users/dixitshingala/Desktop/Project/Code/"
    "New Project/jenga_perception/calibration/camera_swapped_pairs"
)

OUTPUT_DIR = os.path.join(
    DATA_DIR, "cam1_stereo_results"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

SQUARES_X = 18
SQUARES_Y = 11
SQUARE_LENGTH = 0.021
MARKER_LENGTH = 0.015

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_100
)

board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    SQUARE_LENGTH,
    MARKER_LENGTH,
    dictionary
)

detector_params = cv2.aruco.DetectorParameters()

# ==================================================
# 2. DETECT CHARUCO CORNERS
# ==================================================

def detect_charuco(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(image_path)

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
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

        result = cv2.aruco.interpolateCornersCharuco(
            marker_corners,
            marker_ids,
            gray,
            board
        )

        count, charuco_corners, charuco_ids = result

        if (
            charuco_corners is not None
            and charuco_ids is not None
        ):
            for corner, corner_id in zip(
                charuco_corners.reshape(-1, 2),
                charuco_ids.flatten()
            ):
                observations[int(corner_id)] = corner

    return observations, image.shape[1::-1]


# ==================================================
# 3. LOAD THE 10 IMAGE PAIRS
# ==================================================

object_points_left = []
image_points_left = []

object_points_right = []
image_points_right = []

stereo_object_points = []
stereo_image_points_left = []
stereo_image_points_right = []

pair_report = []

board_corners = board.getChessboardCorners()

image_size = None

print("\n===== CAMERA 1 SWAPPED STEREO CALIBRATION =====")

for i in range(1, 11):

    pair = f"pair_{i:03d}"

    left_path = os.path.join(
        DATA_DIR, pair + "_cam1_left.png"
    )

    right_path = os.path.join(
        DATA_DIR, pair + "_cam1_right.png"
    )

    if not os.path.exists(left_path):
        print(pair, "LEFT IMAGE MISSING")
        continue

    if not os.path.exists(right_path):
        print(pair, "RIGHT IMAGE MISSING")
        continue

    left_obs, size_left = detect_charuco(left_path)
    right_obs, size_right = detect_charuco(right_path)

    if size_left != size_right:
        print(pair, "IMAGE SIZE MISMATCH")
        continue

    if image_size is None:
        image_size = size_left

    if size_left != image_size:
        print(pair, "DIFFERENT IMAGE SIZE")
        continue

    # ----------------------------------------------
    # Intrinsic calibration observations
    # ----------------------------------------------

    ids_left = sorted(left_obs.keys())
    ids_right = sorted(right_obs.keys())

    if len(ids_left) >= 8:
        object_points_left.append(
            np.array(
                [board_corners[j] for j in ids_left],
                dtype=np.float32
            )
        )

        image_points_left.append(
            np.array(
                [left_obs[j] for j in ids_left],
                dtype=np.float32
            )
        )

    if len(ids_right) >= 8:
        object_points_right.append(
            np.array(
                [board_corners[j] for j in ids_right],
                dtype=np.float32
            )
        )

        image_points_right.append(
            np.array(
                [right_obs[j] for j in ids_right],
                dtype=np.float32
            )
        )

    # ----------------------------------------------
    # Matching observations for stereo calibration
    # ----------------------------------------------

    common_ids = sorted(
        set(left_obs.keys()) & set(right_obs.keys())
    )

    print(
        f"{pair}: "
        f"Left={len(left_obs)}, "
        f"Right={len(right_obs)}, "
        f"Common={len(common_ids)}"
    )

    if len(common_ids) < 8:
        print("  Skipped for stereo calibration")
        continue

    obj = np.array(
        [board_corners[j] for j in common_ids],
        dtype=np.float32
    )

    img_left = np.array(
        [left_obs[j] for j in common_ids],
        dtype=np.float32
    )

    img_right = np.array(
        [right_obs[j] for j in common_ids],
        dtype=np.float32
    )

    stereo_object_points.append(obj)
    stereo_image_points_left.append(img_left)
    stereo_image_points_right.append(img_right)

    pair_report.append({
        "pair": pair,
        "left_corners": len(left_obs),
        "right_corners": len(right_obs),
        "common_corners": len(common_ids)
    })


# ==================================================
# 4. CHECK DATA
# ==================================================

print("\n===== DATA SUMMARY =====")

print("Image size:", image_size)
print("LEFT calibration sets:", len(object_points_left))
print("RIGHT calibration sets:", len(object_points_right))
print("Stereo calibration sets:", len(stereo_object_points))

if (
    image_size is None
    or len(object_points_left) < 5
    or len(object_points_right) < 5
    or len(stereo_object_points) < 5
):
    raise RuntimeError(
        "Not enough valid image pairs for calibration."
    )


# ==================================================
# 5. CALCULATE LEFT CAMERA INTRINSICS
# ==================================================

print("\n===== LEFT CAMERA INTRINSIC CALIBRATION =====")

rms_left, K_left, D_left, _, _ = cv2.calibrateCamera(
    object_points_left,
    image_points_left,
    image_size,
    None,
    None
)

print("LEFT RMS:", rms_left)
print("LEFT camera matrix:\n", K_left)
print("LEFT distortion:\n", D_left)


# ==================================================
# 6. CALCULATE RIGHT CAMERA INTRINSICS
# ==================================================

print("\n===== RIGHT CAMERA INTRINSIC CALIBRATION =====")

rms_right, K_right, D_right, _, _ = cv2.calibrateCamera(
    object_points_right,
    image_points_right,
    image_size,
    None,
    None
)

print("RIGHT RMS:", rms_right)
print("RIGHT camera matrix:\n", K_right)
print("RIGHT distortion:\n", D_right)


# ==================================================
# 7. STEREO CALIBRATION
# ==================================================

print("\n===== STEREO CALIBRATION =====")

stereo_rms, K_left, D_left, K_right, D_right, R, T, E, F = (
    cv2.stereoCalibrate(
        stereo_object_points,
        stereo_image_points_left,
        stereo_image_points_right,
        K_left,
        D_left,
        K_right,
        D_right,
        image_size,
        flags=cv2.CALIB_FIX_INTRINSIC
    )
)

baseline_mm = np.linalg.norm(T) * 1000

print("\nStereo RMS:", stereo_rms)

print("\nRotation matrix:")
print(R)

print("\nTranslation vector (metres):")
print(T.flatten())

print("\nTranslation vector (millimetres):")
print(T.flatten() * 1000)

print("\nCalculated baseline (mm):")
print(baseline_mm)

print("\nOfficial comparison value: 120 mm")


# ==================================================
# 8. SAVE RESULTS
# ==================================================

T_4x4 = np.eye(4)
T_4x4[:3, :3] = R
T_4x4[:3, 3] = T.flatten()

np.savez(
    os.path.join(OUTPUT_DIR, "camera1_swapped_stereo.npz"),
    K_left=K_left,
    D_left=D_left,
    K_right=K_right,
    D_right=D_right,
    R=R,
    T=T,
    T_4x4=T_4x4,
    baseline_mm=baseline_mm,
    stereo_rms=stereo_rms,
    left_intrinsic_rms=rms_left,
    right_intrinsic_rms=rms_right,
    successful_pairs=len(stereo_object_points)
)

csv_path = os.path.join(
    OUTPUT_DIR, "camera1_swapped_pair_report.csv"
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


# Save a readable summary

summary_path = os.path.join(
    OUTPUT_DIR, "camera1_stereo_summary.txt"
)

with open(summary_path, "w") as file:

    file.write("CAMERA 1 SWAPPED STEREO CALIBRATION\n\n")
    file.write(f"Stereo pairs: {len(stereo_object_points)}\n")
    file.write(f"Image size: {image_size}\n")
    file.write(f"LEFT intrinsic RMS: {rms_left}\n")
    file.write(f"RIGHT intrinsic RMS: {rms_right}\n")
    file.write(f"Stereo RMS: {stereo_rms}\n")
    file.write(f"Translation (metres): {T.flatten()}\n")
    file.write(f"Translation (mm): {T.flatten() * 1000}\n")
    file.write(f"Calculated baseline (mm): {baseline_mm}\n")
    file.write("Official comparison value: 120 mm\n")

print("\n===== CALIBRATION FINISHED =====")
print("Results saved in:")
print(OUTPUT_DIR)
print("\nFiles:")
print("camera1_swapped_stereo.npz")
print("camera1_swapped_pair_report.csv")
print("camera1_stereo_summary.txt")
