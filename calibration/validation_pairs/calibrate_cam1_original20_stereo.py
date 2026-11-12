
import os
import csv
import cv2
import numpy as np

# ============================================================
# 1. SETTINGS
# ============================================================

DATA_DIR = "calibration/four_camera_pairs"

OUTPUT_DIR = (
    "calibration/four_camera_pairs/"
    "cam1_original20_stereo_results"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ChArUco board settings
SQUARES_X = 18
SQUARES_Y = 11
SQUARE_LENGTH = 0.021
MARKER_LENGTH = 0.015

DICTIONARY = cv2.aruco.DICT_4X4_100

MIN_CORNERS = 8

print("OpenCV version:", cv2.__version__)

# ============================================================
# 2. CREATE CHARUCO BOARD
# ============================================================

# Support old and new OpenCV dictionary APIs
if hasattr(cv2.aruco, "getPredefinedDictionary"):
    aruco_dict = cv2.aruco.getPredefinedDictionary(DICTIONARY)
else:
    aruco_dict = cv2.aruco.Dictionary_get(DICTIONARY)

# Support old and new ChArUco board APIs
if hasattr(cv2.aruco, "CharucoBoard"):
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_LENGTH,
        MARKER_LENGTH,
        aruco_dict
    )
else:
    board = cv2.aruco.CharucoBoard_create(
        SQUARES_X,
        SQUARES_Y,
        SQUARE_LENGTH,
        MARKER_LENGTH,
        aruco_dict
    )

# Get 3D coordinates of ChArUco chessboard corners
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

print("\nChArUco board created successfully.")
print("Board corners:", len(board_corners))

# ============================================================
# 3. CREATE MARKER DETECTOR
# ============================================================

if hasattr(cv2.aruco, "ArucoDetector"):

    detector_params = cv2.aruco.DetectorParameters()

    marker_detector = cv2.aruco.ArucoDetector(
        aruco_dict,
        detector_params
    )

else:
    marker_detector = None

# New ChArUco detector, when available
if hasattr(cv2.aruco, "CharucoDetector"):
    charuco_detector = cv2.aruco.CharucoDetector(board)
else:
    charuco_detector = None


# ============================================================
# 4. DETECT CHARUCO CORNERS
# ============================================================

def detect_charuco(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise RuntimeError(
            "Could not read image: " + image_path
        )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Use the newer direct ChArUco detector if available
    if charuco_detector is not None:

        charuco_corners, charuco_ids, marker_corners, marker_ids = (
            charuco_detector.detectBoard(gray)
        )

    else:

        # Detect ArUco markers
        if marker_detector is not None:

            marker_corners, marker_ids, rejected = (
                marker_detector.detectMarkers(gray)
            )

        else:

            marker_corners, marker_ids, rejected = (
                cv2.aruco.detectMarkers(
                    gray,
                    aruco_dict
                )
            )

        if marker_ids is None or len(marker_ids) == 0:
            return {}, gray.shape[::-1]

        # Interpolate ChArUco chessboard corners
        result = cv2.aruco.interpolateCornersCharuco(
            marker_corners,
            marker_ids,
            gray,
            board
        )

        # OpenCV versions may return 3 or 4 values
        if len(result) == 3:
            count, charuco_corners, charuco_ids = result
        else:
            charuco_corners, charuco_ids, _ = result

    if charuco_ids is None or charuco_corners is None:
        return {}, gray.shape[::-1]

    observations = {}

    for corner_id, corner in zip(
        charuco_ids.flatten(),
        charuco_corners
    ):

        observations[int(corner_id)] = (
            corner.reshape(2).astype(np.float32)
        )

    return observations, gray.shape[::-1]


# ============================================================
# 5. LOAD ORIGINAL 20 CAMERA 1 PAIRS
# ============================================================

print("\n========================================")
print("CAMERA 1 - ORIGINAL 20 PAIRS")
print("========================================")

pair_data = []
image_size = None

for i in range(1, 21):

    pair_name = "pair_{:03d}".format(i)

    left_path = os.path.join(
        DATA_DIR,
        pair_name + "_cam1_left.png"
    )

    right_path = os.path.join(
        DATA_DIR,
        pair_name + "_cam1_right.png"
    )

    if not os.path.exists(left_path):
        raise FileNotFoundError(left_path)

    if not os.path.exists(right_path):
        raise FileNotFoundError(right_path)

    left_obs, left_size = detect_charuco(left_path)
    right_obs, right_size = detect_charuco(right_path)

    if left_size != right_size:
        raise RuntimeError(
            "LEFT and RIGHT image sizes differ in " + pair_name
        )

    if image_size is None:
        image_size = left_size

    if left_size != image_size:
        raise RuntimeError(
            "Image size is inconsistent in " + pair_name
        )

    common_ids = sorted(
        set(left_obs.keys()) &
        set(right_obs.keys())
    )

    print(
        "{}: LEFT={}, RIGHT={}, COMMON={}".format(
            pair_name,
            len(left_obs),
            len(right_obs),
            len(common_ids)
        )
    )

    if (
        len(left_obs) < MIN_CORNERS
        or len(right_obs) < MIN_CORNERS
        or len(common_ids) < MIN_CORNERS
    ):

        print("  WARNING: Pair excluded because of too few corners.")
        continue

    pair_data.append({
        "pair": pair_name,
        "left": left_obs,
        "right": right_obs,
        "common_ids": common_ids
    })


print("\nUsable pairs:", len(pair_data), "/ 20")

if len(pair_data) < 5:
    raise RuntimeError(
        "Not enough usable pairs for calibration."
    )


# ============================================================
# 6. PREPARE INTRINSIC CALIBRATION DATA
# ============================================================

left_object_points = []
left_image_points = []

right_object_points = []
right_image_points = []

for data in pair_data:

    # LEFT view
    left_ids = sorted(data["left"].keys())

    left_object_points.append(
        np.asarray(
            [board_corners[x] for x in left_ids],
            dtype=np.float32
        ).reshape(-1, 1, 3)
    )

    left_image_points.append(
        np.asarray(
            [data["left"][x] for x in left_ids],
            dtype=np.float32
        ).reshape(-1, 1, 2)
    )

    # RIGHT view
    right_ids = sorted(data["right"].keys())

    right_object_points.append(
        np.asarray(
            [board_corners[x] for x in right_ids],
            dtype=np.float32
        ).reshape(-1, 1, 3)
    )

    right_image_points.append(
        np.asarray(
            [data["right"][x] for x in right_ids],
            dtype=np.float32
        ).reshape(-1, 1, 2)
    )


# ============================================================
# 7. CALIBRATE LEFT CAMERA INTRINSICS
# ============================================================

print("\n========================================")
print("CALIBRATING CAMERA 1 LEFT")
print("========================================")

left_rms, K_left, D_left, rvecs_left, tvecs_left = (
    cv2.calibrateCamera(
        left_object_points,
        left_image_points,
        image_size,
        None,
        None
    )
)

print("LEFT intrinsic RMS:", left_rms)

print("\nLEFT camera matrix:")
print(K_left)

print("\nLEFT distortion:")
print(D_left)


# ============================================================
# 8. CALIBRATE RIGHT CAMERA INTRINSICS
# ============================================================

print("\n========================================")
print("CALIBRATING CAMERA 1 RIGHT")
print("========================================")

right_rms, K_right, D_right, rvecs_right, tvecs_right = (
    cv2.calibrateCamera(
        right_object_points,
        right_image_points,
        image_size,
        None,
        None
    )
)

print("RIGHT intrinsic RMS:", right_rms)

print("\nRIGHT camera matrix:")
print(K_right)

print("\nRIGHT distortion:")
print(D_right)


# ============================================================
# 9. PREPARE MATCHED STEREO POINTS
# ============================================================

object_points = []
image_points_left = []
image_points_right = []

for data in pair_data:

    ids = data["common_ids"]

    obj = np.asarray(
        [board_corners[x] for x in ids],
        dtype=np.float32
    ).reshape(-1, 1, 3)

    img_left = np.asarray(
        [data["left"][x] for x in ids],
        dtype=np.float32
    ).reshape(-1, 1, 2)

    img_right = np.asarray(
        [data["right"][x] for x in ids],
        dtype=np.float32
    ).reshape(-1, 1, 2)

    object_points.append(obj)
    image_points_left.append(img_left)
    image_points_right.append(img_right)


# ============================================================
# 10. STEREO CALIBRATION
# ============================================================

print("\n========================================")
print("RUNNING CAMERA 1 STEREO CALIBRATION")
print("========================================")

criteria = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    100,
    1e-6
)

(
    stereo_rms,
    K_left,
    D_left,
    K_right,
    D_right,
    R,
    T,
    E,
    F
) = cv2.stereoCalibrate(
    object_points,
    image_points_left,
    image_points_right,
    K_left,
    D_left,
    K_right,
    D_right,
    image_size,
    criteria=criteria,
    flags=cv2.CALIB_FIX_INTRINSIC
)


# ============================================================
# 11. CALCULATE BASELINE
# ============================================================

baseline_m = float(np.linalg.norm(T))
baseline_mm = baseline_m * 1000.0

difference_mm = baseline_mm - 120.0

difference_percent = (
    abs(difference_mm) / 120.0
) * 100.0


# ============================================================
# 12. DISPLAY FINAL RESULTS
# ============================================================

print("\n========================================")
print("FINAL CAMERA 1 CALIBRATION RESULTS")
print("========================================")

print("\nNumber of usable pairs:", len(pair_data))

print("\nLEFT intrinsic RMS:")
print(left_rms)

print("\nRIGHT intrinsic RMS:")
print(right_rms)

print("\nStereo RMS:")
print(stereo_rms)

print("\nRotation LEFT -> RIGHT:")
print(R)

print("\nTranslation LEFT -> RIGHT (metres):")
print(T)

print("\nTranslation LEFT -> RIGHT (millimetres):")
print(T * 1000.0)

print("\nCalculated baseline:")
print("{:.3f} mm".format(baseline_mm))

print("\nOfficial ZED X baseline: 120.000 mm")

print(
    "Difference: {:.3f} mm ({:.2f}%)".format(
        difference_mm,
        difference_percent
    )
)


# ============================================================
# 13. SAVE CALIBRATION PARAMETERS
# ============================================================

npz_path = os.path.join(
    OUTPUT_DIR,
    "camera1_original20_stereo.npz"
)

np.savez(
    npz_path,

    K_left=K_left,
    D_left=D_left,

    K_right=K_right,
    D_right=D_right,

    R_left_to_right=R,
    T_left_to_right=T,

    E=E,
    F=F,

    left_intrinsic_rms=left_rms,
    right_intrinsic_rms=right_rms,
    stereo_rms=stereo_rms,

    baseline_m=baseline_m,
    baseline_mm=baseline_mm
)


# ============================================================
# 14. SAVE PAIR REPORT
# ============================================================

csv_path = os.path.join(
    OUTPUT_DIR,
    "camera1_original20_pair_report.csv"
)

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Pair",
        "Left corners",
        "Right corners",
        "Common corners"
    ])

    for data in pair_data:

        writer.writerow([
            data["pair"],
            len(data["left"]),
            len(data["right"]),
            len(data["common_ids"])
        ])


# ============================================================
# 15. SAVE SUMMARY
# ============================================================

summary_path = os.path.join(
    OUTPUT_DIR,
    "camera1_original20_summary.txt"
)

with open(summary_path, "w") as f:

    f.write("CAMERA 1 ORIGINAL 20-PAIR STEREO CALIBRATION\n")
    f.write("============================================\n\n")

    f.write("Usable pairs: {}\n".format(len(pair_data)))
    f.write("Image size: {}\n\n".format(image_size))

    f.write("LEFT intrinsic RMS: {:.8f}\n".format(left_rms))
    f.write("RIGHT intrinsic RMS: {:.8f}\n".format(right_rms))
    f.write("Stereo RMS: {:.8f}\n\n".format(stereo_rms))

    f.write("LEFT camera matrix:\n")
    f.write(np.array2string(K_left))
    f.write("\n\nRIGHT camera matrix:\n")
    f.write(np.array2string(K_right))

    f.write("\n\nRotation LEFT to RIGHT:\n")
    f.write(np.array2string(R))

    f.write("\n\nTranslation in metres:\n")
    f.write(np.array2string(T))

    f.write("\n\nTranslation in millimetres:\n")
    f.write(np.array2string(T * 1000.0))

    f.write("\n\nCalculated baseline: {:.6f} mm\n".format(baseline_mm))
    f.write("Official baseline: 120.000000 mm\n")
    f.write("Difference: {:.6f} mm\n".format(difference_mm))
    f.write("Difference percentage: {:.4f}%\n".format(difference_percent))


# ============================================================
# 16. FINISHED
# ============================================================

print("\n========================================")
print("CALIBRATION FINISHED")
print("========================================")

print("\nSaved files:")
print(npz_path)
print(csv_path)
print(summary_path)

print("\nAll previous calibration results were left untouched.")
