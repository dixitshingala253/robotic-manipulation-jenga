
import cv2
import numpy as np
import os
import glob
import csv

# ============================================================
# 1. SETTINGS
# ============================================================

DATA_DIR = "calibration/four_camera_pairs"
OUTPUT_DIR = "calibration/four_view_results"

SQUARES_X = 18
SQUARES_Y = 11
SQUARE_LENGTH = 0.021
MARKER_LENGTH = 0.015
DICTIONARY = cv2.aruco.DICT_4X4_100

MIN_CORNERS = 8
MIN_CALIBRATION_IMAGES = 6

VIEWS = [
    "cam1_left",
    "cam1_right",
    "cam2_left",
    "cam2_right"
]

# Four relative transformations to calculate
VIEW_PAIRS = [
    ("cam1_left", "cam1_right"),
    ("cam2_left", "cam2_right"),
    ("cam1_left", "cam2_left"),
    ("cam1_right", "cam2_right")
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. CREATE CHARUCO BOARD
# ============================================================

aruco_dict = cv2.aruco.getPredefinedDictionary(DICTIONARY)

try:
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_LENGTH,
        MARKER_LENGTH,
        aruco_dict
    )
except Exception:
    board = cv2.aruco.CharucoBoard_create(
        SQUARES_X,
        SQUARES_Y,
        SQUARE_LENGTH,
        MARKER_LENGTH,
        aruco_dict
    )

if hasattr(board, "getChessboardCorners"):
    board_corners = np.asarray(
        board.getChessboardCorners(),
        dtype=np.float32
    )
else:
    board_corners = np.asarray(
        board.chessboardCorners,
        dtype=np.float32
    )

detector_parameters = cv2.aruco.DetectorParameters()

# ============================================================
# 3. DETECT CHARUCO CORNERS
# ============================================================

def detect_charuco(image_path):

    image = cv2.imread(image_path)

    if image is None:
        print("Could not read:", image_path)
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect ArUco markers
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(
            aruco_dict,
            detector_parameters
        )
        marker_corners, marker_ids, _ = detector.detectMarkers(gray)
    else:
        marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(
            gray,
            aruco_dict,
            parameters=detector_parameters
        )

    if marker_ids is None or len(marker_ids) == 0:
        return None

    result = cv2.aruco.interpolateCornersCharuco(
        marker_corners,
        marker_ids,
        gray,
        board
    )

    # Handle different OpenCV return orders
    charuco_corners = None
    charuco_ids = None

    for item in result:
        if isinstance(item, np.ndarray):
            if item.ndim == 3 and item.shape[-1] == 2:
                charuco_corners = item
            elif item.ndim == 2 and item.shape[1] == 1:
                charuco_ids = item

    if charuco_corners is None or charuco_ids is None:
        return None

    if len(charuco_ids) < MIN_CORNERS:
        return None

    observations = {}

    for corner_id, corner in zip(
        charuco_ids.flatten(),
        charuco_corners.reshape(-1, 2)
    ):
        observations[int(corner_id)] = corner.astype(np.float32)

    return observations


# ============================================================
# 4. LOAD ALL FOUR VIEWS
# ============================================================

print("\n======================================")
print(" FOUR-VIEW CHARUCO CALIBRATION")
print("======================================")

all_observations = {view: {} for view in VIEWS}
image_size = None

for view in VIEWS:

    print("\nChecking:", view)

    pattern = os.path.join(
        DATA_DIR,
        "pair_*_" + view + ".png"
    )

    image_paths = sorted(glob.glob(pattern))

    for image_path in image_paths:

        pair_name = os.path.basename(image_path).replace(
            "_" + view + ".png", ""
        )

        image = cv2.imread(image_path)

        if image is None:
            print("Unreadable:", image_path)
            continue

        current_size = (image.shape[1], image.shape[0])

        if image_size is None:
            image_size = current_size

        if current_size != image_size:
            print("Wrong image size:", image_path)
            continue

        observations = detect_charuco(image_path)

        if observations is None:
            print(pair_name, "- board not detected sufficiently")
            continue

        all_observations[view][pair_name] = observations

        print(
            pair_name,
            "- detected corners:",
            len(observations)
        )

    print(
        "Usable images for",
        view,
        ":",
        len(all_observations[view])
    )


# ============================================================
# 5. CALIBRATE EACH VIEW INDEPENDENTLY
# ============================================================

intrinsics = {}
calibration_report = []

print("\n======================================")
print(" INTRINSIC CALIBRATION")
print("======================================")

for view in VIEWS:

    object_points = []
    image_points = []

    for pair_name, observations in all_observations[view].items():

        ids = sorted(observations.keys())

        obj = np.array(
            [board_corners[i] for i in ids],
            dtype=np.float32
        )

        img = np.array(
            [observations[i] for i in ids],
            dtype=np.float32
        )

        object_points.append(obj)
        image_points.append(img)

    if len(object_points) < MIN_CALIBRATION_IMAGES:
        print(
            "\nERROR:",
            view,
            "has only",
            len(object_points),
            "usable images."
        )
        print("At least", MIN_CALIBRATION_IMAGES, "are required.")
        continue

    rms, K, distortion, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None
    )

    intrinsics[view] = {
        "K": K,
        "distortion": distortion,
        "rms": rms
    }

    print("\nView:", view)
    print("Calibration RMS:", rms, "pixels")
    print("Camera matrix:")
    print(K)
    print("Distortion:")
    print(distortion)

    calibration_report.append([
        view,
        len(object_points),
        rms
    ])

    np.savez(
        os.path.join(OUTPUT_DIR, view + "_intrinsics.npz"),
        K=K,
        distortion=distortion,
        rms=rms
    )


# ============================================================
# 6. CALCULATE RELATIVE TRANSFORMATIONS
# ============================================================

print("\n======================================")
print(" RELATIVE TRANSFORMATIONS")
print("======================================")

transformation_report = []

for view1, view2 in VIEW_PAIRS:

    print("\n--------------------------------------")
    print(view1, "->", view2)

    if view1 not in intrinsics or view2 not in intrinsics:
        print("SKIPPED: Intrinsic calibration missing.")
        continue

    common_object_points = []
    common_image_points1 = []
    common_image_points2 = []
    used_pairs = []

    common_pair_names = sorted(
        set(all_observations[view1].keys())
        & set(all_observations[view2].keys())
    )

    for pair_name in common_pair_names:

        obs1 = all_observations[view1][pair_name]
        obs2 = all_observations[view2][pair_name]

        common_ids = sorted(set(obs1.keys()) & set(obs2.keys()))

        if len(common_ids) < MIN_CORNERS:
            continue

        obj = np.array(
            [board_corners[i] for i in common_ids],
            dtype=np.float32
        )

        img1 = np.array(
            [obs1[i] for i in common_ids],
            dtype=np.float32
        )

        img2 = np.array(
            [obs2[i] for i in common_ids],
            dtype=np.float32
        )

        common_object_points.append(obj)
        common_image_points1.append(img1)
        common_image_points2.append(img2)
        used_pairs.append(pair_name)

    print("Common image pairs:", len(used_pairs))

    if len(used_pairs) < MIN_CALIBRATION_IMAGES:
        print("SKIPPED: Not enough common image pairs.")
        continue

    K1 = intrinsics[view1]["K"]
    D1 = intrinsics[view1]["distortion"]

    K2 = intrinsics[view2]["K"]
    D2 = intrinsics[view2]["distortion"]

    # Keep independently estimated intrinsic parameters fixed
    flags = cv2.CALIB_FIX_INTRINSIC

    stereo_rms, K1_out, D1_out, K2_out, D2_out, R, T, E, F = (
        cv2.stereoCalibrate(
            common_object_points,
            common_image_points1,
            common_image_points2,
            K1,
            D1,
            K2,
            D2,
            image_size,
            criteria=(
                cv2.TERM_CRITERIA_EPS
                + cv2.TERM_CRITERIA_MAX_ITER,
                100,
                1e-6
            ),
            flags=flags
        )
    )

    # Build 4 x 4 homogeneous transformation matrix
    T_4x4 = np.eye(4, dtype=np.float64)
    T_4x4[:3, :3] = R
    T_4x4[:3, 3] = T.reshape(3)

    print("\nStereo calibration RMS:", stereo_rms, "pixels")
    print("\nRotation matrix:")
    print(R)

    print("\nTranslation in metres:")
    print(T.reshape(3))

    print("\nTranslation in millimetres:")
    print(T.reshape(3) * 1000.0)

    print("\nHomogeneous transformation matrix:")
    print(T_4x4)

    output_name = view1 + "_to_" + view2

    np.savez(
        os.path.join(OUTPUT_DIR, output_name + ".npz"),
        T= T_4x4,
        R=R,
        translation=T,
        stereo_rms=stereo_rms,
        K1=K1,
        D1=D1,
        K2=K2,
        D2=D2,
        used_pairs=np.array(used_pairs)
    )

    transformation_report.append([
        view1,
        view2,
        len(used_pairs),
        stereo_rms,
        T[0][0],
        T[1][0],
        T[2][0]
    ])


# ============================================================
# 7. SAVE REPORTS
# ============================================================

intrinsic_csv = os.path.join(
    OUTPUT_DIR,
    "intrinsic_calibration_report.csv"
)

with open(intrinsic_csv, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "View",
        "Usable images",
        "Calibration RMS (pixels)"
    ])

    writer.writerows(calibration_report)


transform_csv = os.path.join(
    OUTPUT_DIR,
    "relative_transformation_report.csv"
)

with open(transform_csv, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "View 1",
        "View 2",
        "Common image pairs",
        "Stereo RMS (pixels)",
        "Tx (m)",
        "Ty (m)",
        "Tz (m)"
    ])

    writer.writerows(transformation_report)


print("\n======================================")
print(" FOUR-VIEW CALIBRATION FINISHED")
print("======================================")

print("\nResults saved in:")
print(OUTPUT_DIR)

print("\nCheck these files:")
print("intrinsic_calibration_report.csv")
print("relative_transformation_report.csv")
