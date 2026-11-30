import cv2
import numpy as np
import pyzed.sl as sl

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

SERIALS = [44264443, 45762804]
NAMES = ["CAMERA 1", "CAMERA 2"]

CALIBRATION_FILE = (
    "calibration/camera1_to_camera2_final_all20/"
    "camera1_to_camera2_final.npz"
)

SQUARES_X = 18
SQUARES_Y = 11
SQUARE_LENGTH = 0.021
MARKER_LENGTH = 0.015

# --------------------------------------------------
# LOAD EXISTING CAMERA 1 -> CAMERA 2 TRANSFORM
# --------------------------------------------------

data = np.load(CALIBRATION_FILE)
T_C2_from_C1 = data["T_C2_from_C1"]

print("\nLoaded transformation:")
print(T_C2_from_C1)

# --------------------------------------------------
# CREATE CHARUCO DETECTOR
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

detector = cv2.aruco.CharucoDetector(board)

# --------------------------------------------------
# OPEN BOTH ZED CAMERAS
# --------------------------------------------------

cameras = []
images = []
clouds = []

try:
    for i, serial in enumerate(SERIALS):
        zed = sl.Camera()

        init = sl.InitParameters()
        init.set_from_serial_number(serial)
        init.camera_resolution = sl.RESOLUTION.HD1200
        init.camera_fps = 15
        init.coordinate_units = sl.UNIT.METER
        init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        init.depth_mode = sl.DEPTH_MODE.NEURAL

        status = zed.open(init)

        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(
                f"Could not open {NAMES[i]}: {status}"
            )

        cameras.append(zed)
        images.append(sl.Mat())
        clouds.append(sl.Mat())

        print(f"{NAMES[i]} opened: {serial}")

    # --------------------------------------------------
    # READ CURRENT FRAME AND DETECT CHARUCO CORNERS
    # --------------------------------------------------

    def read_camera(index):
        zed = cameras[index]

        if zed.grab() != sl.ERROR_CODE.SUCCESS:
            return None, None, {}, None

        zed.retrieve_image(images[index], sl.VIEW.LEFT)
        zed.retrieve_measure(
            clouds[index],
            sl.MEASURE.XYZRGBA
        )

        frame = images[index].get_data()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        corners, ids, marker_corners, marker_ids = (
            detector.detectBoard(gray)
        )

        observations = {}

        if corners is not None and ids is not None:
            corner_points = np.asarray(
                corners, dtype=np.float64
            ).reshape(-1, 2)

            for j, corner_id in enumerate(ids.flatten()):
                observations[int(corner_id)] = corner_points[j]

        return frame, clouds[index], observations, marker_ids

    # --------------------------------------------------
    # SAMPLE 3D POINT AROUND A DETECTED CORNER
    # --------------------------------------------------

    def sample_xyz(cloud, pixel):
        x = int(round(pixel[0]))
        y = int(round(pixel[1]))

        points = []

        for dy in range(-1, 2):
            for dx in range(-1, 2):
                px = x + dx
                py = y + dy

                if px < 0 or px >= 1920:
                    continue
                if py < 0 or py >= 1200:
                    continue

                err, point = cloud.get_value(px, py)

                if err != sl.ERROR_CODE.SUCCESS:
                    continue

                xyz = np.array(point[:3], dtype=np.float64)

                if not np.all(np.isfinite(xyz)):
                    continue

                if xyz[2] <= 0:
                    continue

                points.append(xyz)

        if len(points) < 3:
            return None

        return np.median(np.array(points), axis=0)

    # --------------------------------------------------
    # COMPARE MATCHING CHARUCO CORNERS
    # --------------------------------------------------

    def analyse(c1_cloud, c2_cloud, obs1, obs2):
        common_ids = sorted(set(obs1.keys()) & set(obs2.keys()))

        print("\nCommon ChArUco corners:", len(common_ids))

        if len(common_ids) == 0:
            print("No common corners detected.")
            return

        results = []

        print("\nID | Error (mm) | Delta X | Delta Y | Delta Z")
        print("-" * 62)

        for corner_id in common_ids:
            p1 = sample_xyz(c1_cloud, obs1[corner_id])
            p2 = sample_xyz(c2_cloud, obs2[corner_id])

            if p1 is None or p2 is None:
                continue

            p1_h = np.append(p1, 1.0)
            p1_in_c2 = (T_C2_from_C1 @ p1_h)[:3]

            delta = (p1_in_c2 - p2) * 1000.0
            error = np.linalg.norm(delta)

            results.append((corner_id, error, delta))

            print(
                f"{corner_id:2d} | "
                f"{error:9.2f} | "
                f"{delta[0]:8.2f} | "
                f"{delta[1]:8.2f} | "
                f"{delta[2]:8.2f}"
            )

        if len(results) == 0:
            print("\nNo valid 3D points. Try improving board visibility.")
            return

        errors = np.array([r[1] for r in results])
        deltas = np.array([r[2] for r in results])

        print("\n========== 3D COMPARISON SUMMARY ==========")
        print("Valid matching 3D points:", len(results))
        print(f"Mean error:   {np.mean(errors):.2f} mm")
        print(f"Median error: {np.median(errors):.2f} mm")
        print(f"3D RMSE:      {np.sqrt(np.mean(errors ** 2)):.2f} mm")
        print(
            "Mean signed XYZ difference (mm):",
            np.round(np.mean(deltas, axis=0), 2)
        )
        print("===========================================\n")

    # --------------------------------------------------
    # LIVE DISPLAY
    # --------------------------------------------------

    print("\n==========================================")
    print("CHARUCO 3D CONSISTENCY TEST")
    print("Keep the board stationary and visible")
    print("in BOTH camera views.")
    print("Press SPACE to compare the current frames.")
    print("Press Q to quit.")
    print("==========================================\n")

    while True:
        frame1, cloud1, obs1, _ = read_camera(0)
        frame2, cloud2, obs2, _ = read_camera(1)

        if frame1 is None or frame2 is None:
            print("Could not grab frames from both cameras.")
            continue

        view1 = cv2.resize(frame1, (640, 400))
        view2 = cv2.resize(frame2, (640, 400))

        cv2.putText(
            view1, f"CAMERA 1: {len(obs1)} corners",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2
        )

        cv2.putText(
            view2, f"CAMERA 2: {len(obs2)} corners",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2
        )

        combined = np.hstack((view1, view2))
        cv2.imshow("ChArUco 3D Consistency", combined)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == 32:
            analyse(cloud1, cloud2, obs1, obs2)

finally:
    for zed in cameras:
        zed.close()

    cv2.destroyAllWindows()
    print("Cameras closed.")
