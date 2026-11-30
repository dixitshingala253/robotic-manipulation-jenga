import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyzed.sl as sl

# Camera 2 configuration
CAMERA_SERIAL = 45762804
SAMPLES = 30
ROI_RADIUS = 5
MIN_VALID_POINTS = 10

OUTPUT_DIR = Path("robot_integration/camera")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

reference_cm = float(input("Enter measured camera-to-target distance in cm: "))
REFERENCE_DISTANCE_M = reference_cm / 100.0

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
    print("Camera 2 open failed:", status)
    raise SystemExit(1)

image = sl.Mat()
cloud = sl.Mat()
runtime = sl.RuntimeParameters()

selected_point = None
samples = []
valid_counts = []

def mouse_callback(event, x, y, flags, userdata):
    global selected_point
    if event == cv2.EVENT_LBUTTONDOWN and selected_point is None:
        selected_point = (x, y)
        print("Selected target pixel:", selected_point)

window = "Camera 2 - Depth Validation"
cv2.namedWindow(window)
cv2.setMouseCallback(window, mouse_callback)

print("\nCamera 2 opened successfully.")
print("Serial:", CAMERA_SERIAL)
print("Reference distance:", REFERENCE_DISTANCE_M, "m")
print("Place a flat target perpendicular to the camera.")
print("Click the centre of the target.")
print("Keep the camera and target stationary.")
print("Press Q to quit.")

try:
    while True:
        if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
            continue

        if camera.retrieve_image(image, sl.VIEW.LEFT) != sl.ERROR_CODE.SUCCESS:
            continue

        if camera.retrieve_measure(cloud, sl.MEASURE.XYZRGBA) != sl.ERROR_CODE.SUCCESS:
            continue

        frame = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)

        if selected_point is not None and len(samples) < SAMPLES:
            x, y = selected_point
            data = cloud.get_data()[:, :, :3]

            x1 = max(0, x - ROI_RADIUS)
            x2 = min(data.shape[1], x + ROI_RADIUS + 1)
            y1 = max(0, y - ROI_RADIUS)
            y2 = min(data.shape[0], y + ROI_RADIUS + 1)

            points = data[y1:y2, x1:x2].reshape(-1, 3)
            valid = np.isfinite(points).all(axis=1)
            valid &= points[:, 2] > 0
            points = points[valid]

            if len(points) >= MIN_VALID_POINTS:
                xyz = np.median(points, axis=0)
                samples.append(xyz)
                valid_counts.append(len(points))
                print(
                    f"Sample {len(samples)}/{SAMPLES}: "
                    f"XYZ={np.round(xyz, 5)} m, "
                    f"valid ROI points={len(points)}"
                )

        if selected_point is not None:
            cv2.circle(frame, selected_point, 8, (0, 255, 0), 2)

        cv2.putText(
            frame,
            f"Samples: {len(samples)}/{SAMPLES}",
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        cv2.imshow(window, frame)

        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break

    if len(samples) == SAMPLES:
        values = np.asarray(samples)
        depth = values[:, 2]

        mean_xyz = np.mean(values, axis=0)
        median_xyz = np.median(values, axis=0)
        std_xyz = np.std(values, axis=0)
        depth_error_mm = (np.median(depth) - REFERENCE_DISTANCE_M) * 1000

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_file = OUTPUT_DIR / f"camera2_depth_{timestamp}.csv"
        summary_file = OUTPUT_DIR / f"camera2_depth_summary_{timestamp}.txt"

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample", "X_m", "Y_m", "Z_m", "valid_roi_points"])
            for i, (xyz, count) in enumerate(zip(values, valid_counts), 1):
                writer.writerow([i, *xyz, count])

        with open(summary_file, "w") as f:
            f.write("CAMERA 2 DEPTH VALIDATION\n")
            f.write(f"Camera serial: {CAMERA_SERIAL}\n")
            f.write(f"Reference distance (m): {REFERENCE_DISTANCE_M}\n")
            f.write(f"Number of samples: {len(values)}\n")
            f.write(f"Mean XYZ (m): {mean_xyz}\n")
            f.write(f"Median XYZ (m): {median_xyz}\n")
            f.write(f"XYZ standard deviation (m): {std_xyz}\n")
            f.write(f"Median measured depth (m): {np.median(depth)}\n")
            f.write(f"Depth standard deviation (mm): {np.std(depth) * 1000}\n")
            f.write(f"Depth error (mm): {depth_error_mm}\n")

        print("\n========== CAMERA 2 RESULTS ==========")
        print("Reference distance:", REFERENCE_DISTANCE_M, "m")
        print("Mean XYZ:", mean_xyz, "m")
        print("Median XYZ:", median_xyz, "m")
        print("XYZ standard deviation:", std_xyz, "m")
        print("Median depth:", np.median(depth), "m")
        print("Depth standard deviation:", np.std(depth) * 1000, "mm")
        print("Depth error:", depth_error_mm, "mm")
        print("CSV:", csv_file)
        print("Summary:", summary_file)

    else:
        print(f"\nTest incomplete: collected {len(samples)}/{SAMPLES} samples.")

finally:
    camera.close()
    cv2.destroyAllWindows()
    print("Camera 2 closed.")
