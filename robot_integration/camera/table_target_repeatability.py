import cv2
import csv
import time
import numpy as np
import pyzed.sl as sl
from datetime import datetime

# Camera settings
CAMERA_SERIAL = 44264443
ROI_RADIUS = 5
MIN_VALID_POINTS = 10
NUMBER_OF_SAMPLES = 30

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
    print("Camera open failed:", status)
    raise SystemExit(1)

print("Camera 1 opened successfully.")

image = sl.Mat()
cloud = sl.Mat()
runtime = sl.RuntimeParameters()

pending_click = None
selected_pixel = None
samples = []
collecting = False


def mouse_callback(event, x, y, flags, userdata):
    global pending_click

    if event == cv2.EVENT_LBUTTONDOWN:
        pending_click = (x, y)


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


def save_results(values, pixel):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = (
        "robot_integration/camera/"
        f"table_target_camera1_{timestamp}.csv"
    )

    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sample", "X_m", "Y_m", "Z_m"])

        for i, xyz in enumerate(values, start=1):
            writer.writerow([i, xyz[0], xyz[1], xyz[2]])

    print("\n========== CAMERA MEASUREMENT RESULTS ==========")
    print("Selected pixel:", pixel)
    print("Number of samples:", len(values))
    print("Mean XYZ (m):", np.mean(values, axis=0))
    print("Standard deviation XYZ (m):", np.std(values, axis=0))
    print("Minimum XYZ (m):", np.min(values, axis=0))
    print("Maximum XYZ (m):", np.max(values, axis=0))
    print("CSV saved:", filename)


window_name = "Camera 1 - Table Target Measurement"

cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(window_name, mouse_callback)

print("\nINSTRUCTIONS")
print("1. Keep the camera and table marker stationary.")
print("2. Click the centre of the marker on the table.")
print("3. The program will collect 30 measurements.")
print("4. Press R to repeat the measurement.")
print("5. Press Q to quit.")

try:
    while True:

        if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
            continue

        camera.retrieve_image(image, sl.VIEW.LEFT)
        measure_status = camera.retrieve_measure(
            cloud, sl.MEASURE.XYZRGBA
        )

        if measure_status != sl.ERROR_CODE.SUCCESS:
            continue

        frame = image.get_data()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        data = cloud.get_data()[:, :, :3]

        if pending_click is not None and not collecting:
            selected_pixel = pending_click
            pending_click = None
            samples = []
            collecting = True
            print("\nSelected table pixel:", selected_pixel)
            print("Collecting measurements...")

        if collecting and selected_pixel is not None:
            x, y = selected_pixel
            position, valid_count = get_3d_position(data, x, y)

            if position is not None:
                samples.append(position)

                print(
                    f"Sample {len(samples)}/{NUMBER_OF_SAMPLES}: "
                    f"{position} | valid ROI pixels: {valid_count}"
                )

            if len(samples) >= NUMBER_OF_SAMPLES:
                save_results(np.array(samples), selected_pixel)
                collecting = False

        if selected_pixel is not None:
            cv2.circle(frame, selected_pixel, 10, (0, 255, 0), 3)

        if collecting:
            instruction = (
                f"Collecting: {len(samples)}/{NUMBER_OF_SAMPLES}"
            )
        elif selected_pixel is not None:
            instruction = "Measurement complete - press R to repeat"
        else:
            instruction = "Click the centre of the table marker"

        cv2.putText(
            frame, instruction, (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
        )

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("r"):
            pending_click = None
            selected_pixel = None
            samples = []
            collecting = False
            print("\nReset. Click the table marker again.")

finally:
    camera.close()
    cv2.destroyAllWindows()
    print("Camera closed.")
