import cv2
import numpy as np
import glob
import os
import csv

# ChArUco board settings
ROWS = 11
COLS = 18
SQUARE_SIZE = 0.021
MARKER_SIZE = 0.015
DICTIONARY = cv2.aruco.DICT_4X4_100

dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
board = cv2.aruco.CharucoBoard(
    (COLS, ROWS), SQUARE_SIZE, MARKER_SIZE, dictionary
)
parameters = cv2.aruco.DetectorParameters()

CAMERAS = {
    "Camera 1": {
        "image_dir": "calibration/camera1/flat_new",
        "output": "calibration/camera1/camera1_intrinsics_flat_new.npz",
        "csv": "calibration/camera1/camera1_intrinsics_errors_flat_new.csv"
    },
    "Camera 2": {
        "image_dir": "calibration/camera2/flat_new",
        "output": "calibration/camera2/camera2_intrinsics_flat_new.npz",
        "csv": "calibration/camera2/camera2_intrinsics_errors_flat_new.csv"
    }
}

def calibrate_camera(name, config):
    image_files = sorted(
        glob.glob(os.path.join(config["image_dir"], "*.jpg")) +
        glob.glob(os.path.join(config["image_dir"], "*.jpeg")) +
        glob.glob(os.path.join(config["image_dir"], "*.png"))
    )

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)
    print("Images found:", len(image_files))

    all_corners = []
    all_ids = []
    valid_files = []
    image_size = None

    for filename in image_files:
        image = cv2.imread(filename)

        if image is None:
            print("Could not read:", filename)
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if image_size is None:
            image_size = gray.shape[::-1]
        elif image_size != gray.shape[::-1]:
            print("Different image size, skipped:", filename)
            continue

        marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(
            gray, dictionary, parameters=parameters
        )

        if marker_ids is None:
            print("No markers:", os.path.basename(filename))
            continue

        count, charuco_corners, charuco_ids = (
            cv2.aruco.interpolateCornersCharuco(
                marker_corners, marker_ids, gray, board
            )
        )

        if charuco_corners is None or charuco_ids is None or count < 8:
            print("Not enough ChArUco corners:", os.path.basename(filename))
            continue

        all_corners.append(charuco_corners)
        all_ids.append(charuco_ids)
        valid_files.append(filename)

        print(os.path.basename(filename), ":", count, "corners")

    print("\nValid images:", len(all_corners))

    if len(all_corners) < 5:
        print("ERROR: At least 5 valid images are required.")
        return

    result = cv2.aruco.calibrateCameraCharuco(
        all_corners,
        all_ids,
        board,
        image_size,
        None,
        None
    )

    global_rmse, camera_matrix, dist_coeffs, rvecs, tvecs = result

    board_points = board.getChessboardCorners()
    rows = []

    for i, filename in enumerate(valid_files):
        ids = all_ids[i].flatten()
        object_points = board_points[ids].astype(np.float32)
        observed = all_corners[i].reshape(-1, 2)

        projected, _ = cv2.projectPoints(
            object_points,
            rvecs[i],
            tvecs[i],
            camera_matrix,
            dist_coeffs
        )
        projected = projected.reshape(-1, 2)

        errors = np.linalg.norm(observed - projected, axis=1)

        rows.append({
            "image": os.path.basename(filename),
            "charuco_corners": len(errors),
            "rmse_px": float(np.sqrt(np.mean(errors ** 2))),
            "mean_error_px": float(np.mean(errors)),
            "median_error_px": float(np.median(errors)),
            "maximum_error_px": float(np.max(errors))
        })

    print("\nGLOBAL REPROJECTION RMSE:", global_rmse, "pixels")
    print("\nCamera matrix:\n", camera_matrix)
    print("\nDistortion coefficients:\n", dist_coeffs)

    os.makedirs(os.path.dirname(config["output"]), exist_ok=True)

    np.savez(
        config["output"],
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_width=image_size[0],
        image_height=image_size[1],
        reprojection_error=global_rmse,
        valid_images=len(all_corners)
    )

    with open(config["csv"], "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nPER-IMAGE ERROR SUMMARY")
    print("-" * 55)

    for row in rows:
        print(
            f"{row['image']}: "
            f"corners={row['charuco_corners']}, "
            f"RMSE={row['rmse_px']:.4f}px, "
            f"mean={row['mean_error_px']:.4f}px, "
            f"median={row['median_error_px']:.4f}px, "
            f"max={row['maximum_error_px']:.4f}px"
        )

    print("\nSaved calibration:", config["output"])
    print("Saved error report:", config["csv"])

for camera_name, camera_config in CAMERAS.items():
    calibrate_camera(camera_name, camera_config)

print("\nBOTH CAMERA CALIBRATIONS FINISHED.")
