
import csv
import cv2
import numpy as np
import pyzed.sl as sl

# ---------------- CAMERA SETTINGS ----------------

CAMERA_SERIAL = 44264443
ROI_RADIUS = 5
MIN_VALID_POINTS = 10
REQUIRED_SAMPLES = 9

OUTPUT_FILE = (
    "robot_integration/camera/table_plane_points_camera1.csv"
)

# ---------------- OPEN CAMERA 1 ----------------

camera = sl.Camera()

init = sl.InitParameters()
init.set_from_serial_number(CAMERA_SERIAL)
init.camera_resolution = sl.RESOLUTION.HD1200
init.camera_fps = 15
init.depth_mode = sl.DEPTH_MODE.NEURAL_LIGHT
init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
init.coordinate_units = sl.UNIT.METER

status = camera.open(init)

if status != sl.ERROR_CODE.SUCCESS:
    print("Camera 1 open failed:", status)
    raise SystemExit(1)

print("Camera 1 opened successfully.")

image = sl.Mat()
cloud = sl.Mat()
runtime = sl.RuntimeParameters()

samples = []
pending_click = None


# ---------------- MOUSE CALLBACK ----------------

def mouse_callback(event, x, y, flags, userdata):
    global pending_click

    if event == cv2.EVENT_LBUTTONDOWN:
        pending_click = (x, y)


# ---------------- 3D MEASUREMENT ----------------

def get_3d_position(data, x, y):

    x1 = max(0, x - ROI_RADIUS)
    x2 = min(data.shape[1], x + ROI_RADIUS + 1)

    y1 = max(0, y - ROI_RADIUS)
    y2 = min(data.shape[0], y + ROI_RADIUS + 1)

    roi = data[y1:y2, x1:x2, :3]
    points = roi.reshape(-1, 3)

    valid = np.isfinite(points).all(axis=1)
    valid &= points[:, 2] > 0

    points = points[valid]

    if len(points) < MIN_VALID_POINTS:
        return None, len(points)

    return np.median(points, axis=0), len(points)


# ---------------- PLANE FITTING ----------------

def fit_plane(points):

    points = np.asarray(points)

    centre = np.mean(points, axis=0)

    centered = points - centre

    # SVD finds the direction perpendicular to the best-fit plane.
    _, _, vh = np.linalg.svd(centered)

    normal = vh[-1]

    normal = normal / np.linalg.norm(normal)

    # Plane equation: normal . XYZ + d = 0
    d = -np.dot(normal, centre)

    # Signed distance from each measured point to the plane.
    residuals = np.dot(points, normal) + d

    rms = np.sqrt(np.mean(residuals ** 2))
    max_error = np.max(np.abs(residuals))

    return normal, d, residuals, rms, max_error


# ---------------- DISPLAY ----------------

window_name = "Camera 1 - Table Plane Measurement"

cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(window_name, mouse_callback)

print("\nINSTRUCTIONS")
print("1. Click an EMPTY position on the tabletop.")
print("2. Choose positions spread across the visible table.")
print("3. Avoid blocks, table edges and shadows.")
print("4. Collect 9 different positions.")
print("5. Press R to restart.")
print("6. Press Q to quit.")

print("\nWaiting for table measurements...")

try:

    while True:

        if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
            continue

        camera.retrieve_image(image, sl.VIEW.LEFT)
        camera.retrieve_measure(cloud, sl.MEASURE.XYZRGBA)

        frame = image.get_data()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        data = cloud.get_data()[:, :, :3]

        # Process one click.
        if pending_click is not None:

            x, y = pending_click
            pending_click = None

            if len(samples) < REQUIRED_SAMPLES:

                position, valid_count = get_3d_position(
                    data, x, y
                )

                if position is None:

                    print(
                        "Invalid measurement at",
                        (x, y),
                        "Valid points:",
                        valid_count
                    )

                else:

                    samples.append({
                        "pixel_x": x,
                        "pixel_y": y,
                        "xyz": position
                    })

                    print(
                        f"\nTABLE POINT {len(samples)}/{REQUIRED_SAMPLES}"
                    )

                    print("Image pixel:", (x, y))
                    print("Camera XYZ (m):", position)
                    print("Valid ROI points:", valid_count)

                    if len(samples) == REQUIRED_SAMPLES:

                        points = np.array([
                            item["xyz"] for item in samples
                        ])

                        normal, d, residuals, rms, max_error = (
                            fit_plane(points)
                        )

                        print("\n========== TABLE PLANE RESULTS ==========")

                        print("Number of points:", len(points))
                        print("Plane normal:", normal)
                        print("Plane equation:")
                        print(
                            f"{normal[0]:.8f} * X + "
                            f"{normal[1]:.8f} * Y + "
                            f"{normal[2]:.8f} * Z + "
                            f"{d:.8f} = 0"
                        )

                        print(
                            "RMS plane residual:",
                            rms * 1000,
                            "mm"
                        )

                        print(
                            "Maximum absolute residual:",
                            max_error * 1000,
                            "mm"
                        )

                        print("\nIndividual residuals (mm):")

                        for i, residual in enumerate(residuals):
                            print(
                                f"Point {i + 1}: "
                                f"{residual * 1000:.3f}"
                            )

                        with open(
                            OUTPUT_FILE,
                            "w",
                            newline=""
                        ) as file:

                            writer = csv.writer(file)

                            writer.writerow([
                                "pixel_x",
                                "pixel_y",
                                "X_m",
                                "Y_m",
                                "Z_m"
                            ])

                            for item in samples:

                                x3, y3, z3 = item["xyz"]

                                writer.writerow([
                                    item["pixel_x"],
                                    item["pixel_y"],
                                    x3,
                                    y3,
                                    z3
                                ])

                        print("\nMeasurements saved to:")
                        print(OUTPUT_FILE)

                        print(
                            "\nPress R to restart or Q to quit."
                        )

        # Draw all collected points.
        for index, item in enumerate(samples):

            px = item["pixel_x"]
            py = item["pixel_y"]

            cv2.circle(
                frame,
                (px, py),
                9,
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                str(index + 1),
                (px + 12, py - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        if len(samples) < REQUIRED_SAMPLES:

            instruction = (
                f"Click empty table position: "
                f"{len(samples) + 1}/{REQUIRED_SAMPLES}"
            )

        else:

            instruction = "Plane measured - Press R to restart"

        cv2.putText(
            frame,
            instruction,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("r"):

            samples.clear()
            pending_click = None

            print("\nMeasurements reset.")
            print("Click the first empty table position.")

finally:

    camera.close()
    cv2.destroyAllWindows()

    print("Camera closed.")

