import os
import cv2
import numpy as np
import pyzed.sl as sl

# ============================================================
# SETTINGS
# ============================================================

SERIALS = [44264443, 45762804]

VIEW_NAMES = [
    "CAM1 LEFT",
    "CAM1 RIGHT",
    "CAM2 LEFT",
    "CAM2 RIGHT"
]

CALIBRATION_FILE = (
    "calibration/camera1_to_camera2_stereo_v2/"
    "camera1_to_camera2_stereo_v2.npz"
)

DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 400

SCALE_X = 1920 / DISPLAY_WIDTH
SCALE_Y = 1200 / DISPLAY_HEIGHT

# ============================================================
# LOAD CALIBRATION
# ============================================================

if not os.path.exists(CALIBRATION_FILE):
    raise FileNotFoundError(CALIBRATION_FILE)

data = np.load(CALIBRATION_FILE)

if "T_C2_from_C1" not in data:
    raise KeyError("T_C2_from_C1 not found")

T_C2_FROM_C1 = data["T_C2_from_C1"]

print("\nCalibration loaded:")
print(CALIBRATION_FILE)

# ============================================================
# INITIALISE DATA
# ============================================================

cameras = []

images = [sl.Mat() for _ in range(4)]
clouds = [sl.Mat() for _ in range(4)]

runtimes = [
    sl.RuntimeParameters(),
    sl.RuntimeParameters()
]

frames = [None] * 4

selected_points = [None] * 4
selected_pixels = [None] * 4

# ============================================================
# COMPARISON
# ============================================================

def print_xyz(name, point):
    print(
        name,
        "XYZ (mm):",
        np.round(point * 1000, 3)
    )


def compare_points():

    print("\n" + "=" * 65)
    print("             FOUR-VIEW 3D POINT COMPARISON")
    print("=" * 65)

    for i in range(4):
        print_xyz(VIEW_NAMES[i], selected_points[i])

    # Camera 1 LEFT vs RIGHT
    c1_difference = selected_points[1] - selected_points[0]

    print("\nCAMERA 1: RIGHT - LEFT (RAW DIFFERENCE)")
    print("XYZ (mm):", np.round(c1_difference * 1000, 3))
    print(
        "Distance (mm):",
        round(np.linalg.norm(c1_difference) * 1000, 3)
    )

    # Camera 2 LEFT vs RIGHT
    c2_difference = selected_points[3] - selected_points[2]

    print("\nCAMERA 2: RIGHT - LEFT (RAW DIFFERENCE)")
    print("XYZ (mm):", np.round(c2_difference * 1000, 3))
    print(
        "Distance (mm):",
        round(np.linalg.norm(c2_difference) * 1000, 3)
    )

    # Camera 1 LEFT -> Camera 2 LEFT
    c1_left = selected_points[0]
    c2_left_direct = selected_points[2]

    c1_h = np.append(c1_left, 1.0)

    c2_left_transformed = (
        T_C2_FROM_C1 @ c1_h
    )[:3]

    difference = c2_left_transformed - c2_left_direct
    distance = np.linalg.norm(difference)

    print("\n" + "-" * 65)
    print("CAMERA 1 LEFT -> CAMERA 2 LEFT")
    print("-" * 65)

    print_xyz("CAMERA 2 LEFT DIRECT", c2_left_direct)
    print_xyz("CAMERA 2 LEFT TRANSFORMED", c2_left_transformed)

    print("\nTRANSFORMED - DIRECT")
    print("X:", round(difference[0] * 1000, 3), "mm")
    print("Y:", round(difference[1] * 1000, 3), "mm")
    print("Z:", round(difference[2] * 1000, 3), "mm")

    print("\nTOTAL 3D ERROR:", round(distance * 1000, 3), "mm")

    print("=" * 65)
    print("All four points selected.")
    print("Press R to reset and select again.")
    print("Press Q to quit.")
    print("=" * 65)


# ============================================================
# MOUSE CALLBACK
# ============================================================

def mouse_callback(event, x, y, flags, param):

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if x < 0 or x >= 2 * DISPLAY_WIDTH:
        return

    if y < 0 or y >= 2 * DISPLAY_HEIGHT:
        return

    column = x // DISPLAY_WIDTH
    row = y // DISPLAY_HEIGHT

    view_index = int(row * 2 + column)

    local_x = x % DISPLAY_WIDTH
    local_y = y % DISPLAY_HEIGHT

    px = int(local_x * SCALE_X)
    py = int(local_y * SCALE_Y)

    err, point = clouds[view_index].get_value(px, py)

    if err != sl.ERROR_CODE.SUCCESS:
        print(VIEW_NAMES[view_index], ": Could not read point.")
        return

    xyz = np.array(point[:3], dtype=float)

    if not np.all(np.isfinite(xyz)) or xyz[2] <= 0:
        print(VIEW_NAMES[view_index], ": Invalid depth. Try again.")
        return

    selected_points[view_index] = xyz
    selected_pixels[view_index] = (local_x, local_y)

    print("\nSelected:", VIEW_NAMES[view_index])
    print("Pixel:", px, py)
    print("XYZ (metres):", np.round(xyz, 6))
    print("XYZ (mm):", np.round(xyz * 1000, 3))

    if all(p is not None for p in selected_points):
        compare_points()


# ============================================================
# MAIN PROGRAM
# ============================================================

try:

    # OPEN BOTH CAMERAS
    for serial in SERIALS:

        cam = sl.Camera()

        init = sl.InitParameters()
        init.set_from_serial_number(serial)

        init.camera_resolution = sl.RESOLUTION.HD1200
        init.camera_fps = 15

        init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        init.coordinate_units = sl.UNIT.METER

        init.depth_mode = sl.DEPTH_MODE.NEURAL_LIGHT

        # Enable RIGHT-side point cloud
        init.enable_right_side_measure = True

        status = cam.open(init)

        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(
                "Could not open camera {}: {}".format(serial, status)
            )

        cameras.append(cam)
        print("Opened camera:", serial)

    print("\nBoth cameras opened successfully.")

    # CREATE FOUR-VIEW WINDOW
    window = "FOUR CAMERA 3D POINT COMPARISON"

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 800)
    cv2.setMouseCallback(window, mouse_callback)

    print("\nFOUR CAMERA VIEWS:")
    print("Top-left:     CAMERA 1 LEFT")
    print("Top-right:    CAMERA 1 RIGHT")
    print("Bottom-left:  CAMERA 2 LEFT")
    print("Bottom-right: CAMERA 2 RIGHT")

    print("\nSelect the SAME physical point in all four views.")
    print("R = Reset selections")
    print("Q = Quit")

    # LIVE LOOP
    while True:

        for camera_index, cam in enumerate(cameras):

            status = cam.grab(runtimes[camera_index])

            if status != sl.ERROR_CODE.SUCCESS:
                continue

            left_index = camera_index * 2
            right_index = left_index + 1

            # LEFT IMAGE
            cam.retrieve_image(
                images[left_index],
                sl.VIEW.LEFT
            )

            # LEFT POINT CLOUD
            left_status = cam.retrieve_measure(
                clouds[left_index],
                sl.MEASURE.XYZRGBA
            )

            # RIGHT IMAGE
            cam.retrieve_image(
                images[right_index],
                sl.VIEW.RIGHT
            )

            # RIGHT POINT CLOUD
            right_status = cam.retrieve_measure(
                clouds[right_index],
                sl.MEASURE.XYZRGBA_RIGHT
            )

            if (
                left_status != sl.ERROR_CODE.SUCCESS
                or right_status != sl.ERROR_CODE.SUCCESS
            ):
                print(
                    "Point cloud retrieval problem:",
                    camera_index + 1
                )
                continue

            # CONVERT AND RESIZE BOTH IMAGES
            for index in [left_index, right_index]:

                raw = images[index].get_data()

                frame = cv2.cvtColor(
                    raw,
                    cv2.COLOR_BGRA2BGR
                )

                frame = cv2.resize(
                    frame,
                    (DISPLAY_WIDTH, DISPLAY_HEIGHT)
                )

                frames[index] = frame

        # DISPLAY FOUR VIEWS
        if all(frame is not None for frame in frames):

            display_frames = []

            for i in range(4):

                frame = frames[i].copy()

                cv2.putText(
                    frame,
                    VIEW_NAMES[i],
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                if selected_pixels[i] is not None:

                    cv2.circle(
                        frame,
                        selected_pixels[i],
                        8,
                        (0, 0, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        "SELECTED",
                        (15, 65),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                display_frames.append(frame)

            top = np.hstack(display_frames[0:2])
            bottom = np.hstack(display_frames[2:4])

            combined = np.vstack([top, bottom])

            cv2.imshow(window, combined)

        # KEYBOARD
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q")):
            break

        elif key in (ord("r"), ord("R")):

            selected_points = [None] * 4
            selected_pixels = [None] * 4

            print("\nAll selections reset.")

finally:

    for cam in cameras:
        cam.close()

    cv2.destroyAllWindows()

    print("\nBoth cameras closed.")
