import cv2
import numpy as np
import os

DATA_DIR = "calibration/four_camera_pairs"
OUTPUT_DIR = "calibration/camera1_to_camera2_final_all20"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Latest confirmed ZED factory rectified intrinsics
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

# ChArUco board
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_100
)

board = cv2.aruco.CharucoBoard(
    (18, 11), 0.021, 0.015, dictionary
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

    result = {}
    if corners is not None and ids is not None:
        for point, corner_id in zip(
            corners.reshape(-1, 2), ids.flatten()
        ):
            result[int(corner_id)] = point.astype(np.float64)

    return result, gray.shape[::-1]

objects = []
images1 = []
images2 = []
image_size = None

print("OpenCV:", cv2.__version__)
print("\n===== DETECTING ALL 20 PAIRS =====")

for i in range(1, 21):
    name = f"pair_{i:03d}"

    path1 = os.path.join(
        DATA_DIR, name + "_cam1_left.png"
    )
    path2 = os.path.join(
        DATA_DIR, name + "_cam2_left.png"
    )

    obs1, size1 = detect(path1)
    obs2, size2 = detect(path2)

    if size1 != size2:
        raise RuntimeError(f"{name}: image size mismatch")

    if image_size is None:
        image_size = size1

    common = sorted(set(obs1) & set(obs2))

    print(
        f"{name}: C1={len(obs1)}, C2={len(obs2)}, "
        f"COMMON={len(common)}"
    )

    if len(common) < 8:
        print("ERROR: Too few common corners.")
        raise RuntimeError(f"Cannot use {name}")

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

    objects.append(obj)
    images1.append(img1)
    images2.append(img2)

if len(objects) != 20:
    raise RuntimeError(
        f"Expected 20 pairs, found {len(objects)}"
    )

print("\nUsing all 20 pairs.")
print("Image size:", image_size)

print("\n===== FINAL JOINT STEREO CALIBRATION =====")

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    200,
    1e-8
)

rms, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    objects,
    images1,
    images2,
    K1.copy(),
    D1.copy(),
    K2.copy(),
    D2.copy(),
    image_size,
    criteria=criteria,
    flags=cv2.CALIB_FIX_INTRINSIC
)

transform = np.eye(4)
transform[:3, :3] = R
transform[:3, 3] = T.reshape(3)

distance_mm = float(np.linalg.norm(T) * 1000)

print("\n===== FINAL CAMERA 1 -> CAMERA 2 RESULT =====")
print("Training pairs:", len(objects))
print("Stereo RMS:", rms)
print("\nRotation:")
print(R)
print("\nTranslation (metres):")
print(T.reshape(3))
print("\nTranslation (mm):")
print(T.reshape(3) * 1000)
print("\nTranslation distance (mm):", distance_mm)
print("\nTransformation:")
print(transform)

np.savez(
    os.path.join(OUTPUT_DIR, "camera1_to_camera2_final.npz"),
    T_C2_from_C1=transform,
    R=R,
    T=T,
    K1=K1,
    K2=K2,
    D1=D1,
    D2=D2,
    stereo_rms=rms,
    image_size=image_size,
    number_of_pairs=len(objects)
)

with open(
    os.path.join(OUTPUT_DIR, "calibration_summary.txt"), "w"
) as f:
    f.write("FINAL CAMERA 1 TO CAMERA 2 CALIBRATION\n")
    f.write(f"OpenCV version: {cv2.__version__}\n")
    f.write(f"Image size: {image_size}\n")
    f.write(f"Image pairs: {len(objects)}\n")
    f.write(f"Stereo RMS: {rms}\n")
    f.write(f"Translation (mm): {T.reshape(3) * 1000}\n")
    f.write(f"Translation distance (mm): {distance_mm}\n")
    f.write(f"Transformation:\n{transform}\n")

print("\nSaved final result in:", OUTPUT_DIR)
print("Previous calibration results were not overwritten.")
