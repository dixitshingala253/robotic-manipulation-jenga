import os
import sys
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

DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 400
SCALE = 3  # Original camera image: 1920 x 1200

# --------------------------------------------------
# LOAD CALIBRATION
# --------------------------------------------------

if not os.path.exists(CALIBRATION_FILE):
    raise FileNotFoundError(
        f"Calibration file not found: {CALIBRATION_FILE}"
    )

data = np.load(CALIBRATION_FILE)

if "T_C2_from_C1" not in data:
    raise KeyError("T_C2_from_C1 not found in calibration file")

T = data["T_C2_from_C1"]

print("\nCalibration loaded:")
print(CALIBRATION_FILE)

# --------------------------------------------------
# CAMERA SETUP
# --------------------------------------------------

cameras = []
images = [sl.Mat(), sl.Mat()]
clouds = [sl.Mat(), sl.Mat()]
runtimes = [sl.RuntimeParameters(), sl.RuntimeParameters()]

selected_points = [None, None]
selected_pixels = [None, None]

def compare_points():
    c1 = selected_points[0]
    c2_expected = selected_points[1]

    c1_h = np.append(c1, 1.0)
    c2_transformed = (T @ c1_h)[:3]

    difference = c2_transformed - c2_expected
    distance = np.linalg.norm(difference)

    print("\n" + "=" * 55)
    print("             3D POINT COMPARISON")
    print("=" * 55)

    print("\nCAMERA 1 - DIRECT MEASUREMENT")
    print("XYZ (mm):", np.round(c1 * 1000, 3))

    print("\nCAMERA 2 - DIRECT MEASUREMENT (EXPECTED)")
    print("XYZ (mm):", np.round(c2_expected * 1000, 3))

    print("\nCAMERA 1 -> CAMERA 2 TRANSFORMED RESULT")
    print("XYZ (mm):", np.round(c2_transformed * 1000, 3))

    print("\nDIFFERENCE (TRANSFORMED - EXPECTED)")
    print("X:", round(difference[0] * 1000, 3), "mm")
    print("Y:", round(difference[1] * 1000, 3), "mm")
    print("Z:", round(difference[2] * 1000, 3), "mm")

    print("\nTOTAL 3D DISTANCE ERROR")
    print(round(distance * 1000, 3), "mm")

    print("=" * 55)
    print("Click again to select new points.")
    print("Press R to reset both selections, Q to quit.\n")


def mouse_callback(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if y >= DISPLAY_HEIGHT:
        return

    camera_index = 0 if x < DISPLAY_WIDTH else 1

    local_x = x if camera_index == 0 else x - DISPLAY_WIDTH

    px = int(local_x * SCALE)
    py = int(y * SCALE)

    err, point = clouds[camera_index].get_value(px, py)

    if err != sl.ERROR_CODE.SUCCESS:
        print(NAMES[camera_index], ": Could not read 3D point.")
        return

    xyz = np.array(point[:3], dtype=float)

    if not np.all(np.isfinite(xyz)) or xyz[2] <= 0:
        print(NAMES[camera_index], ": Invalid depth. Try another point.")
        return

    selected_points[camera_index] = xyz
    selected_pixels[camera_index] = (local_x, y)

    print("\n", NAMES[camera_index], "selected")
    print("Pixel:", px, py)
    print("XYZ (metres):", np.round(xyz, 6))
    print("XYZ (mm):", np.round(xyz * 1000, 3))

    if all(p is not None for p in selected_points):
        compare_points()


try:
    for serial in SERIALS:
        cam = sl.Camera()

        init = sl.InitParameters()
        init.set_from_serial_number(serial)
        init.camera_resolution = sl.RESOLUTION.HD1200
        init.camera_fps = 15
        init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        init.coordinate_units = sl.UNIT.METER
        init.depth_mode = sl.DEPTH_MODE.NEURAL_LIGHT

        status = cam.open(init)

        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(
                f"Could not open camera {serial}: {status}"
            )

        cameras.append(cam)
        print("Opened camera:", serial)

    print("\nBoth cameras opened successfully.")
    print("\nClick the SAME physical point in both camera views.")
    print("Press R to reset selections.")
    print("Press Q to quit.")

    window = "3D Point Comparison"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, mouse_callback)

    while True:
        frames = []

        for i, cam in enumerate(cameras):
            if cam.grab(runtimes[i]) != sl.ERROR_CODE.SUCCESS:
                continue

            cam.retrieve_image(images[i], sl.VIEW.LEFT)
            cam.retrieve_measure(clouds[i], sl.MEASURE.XYZRGBA)

            frame = images[i].get_data()
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            frame = cv2.resize(
                frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT)
            )

            cv2.putText(
                frame, NAMES[i], (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0), 2
            )

            if selected_pixels[i] is not None:
                cv2.circle(
                    frame, selected_pixels[i], 8,
                    (0, 0, 255), 2
                )
                cv2.putText(
                    frame, "POINT SELECTED", (15, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2
                )

            frames.append(frame)

        if len(frames) == 2:
            combined = np.hstack(frames)
            cv2.imshow(window, combined)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q")):
            break

        elif key in (ord("r"), ord("R")):
            selected_points = [None, None]
            selected_pixels = [None, None]
            print("\nBoth point selections reset.")

finally:
    for cam in cameras:
        cam.close()

    cv2.destroyAllWindows()
    print("\nBoth cameras closed.")
