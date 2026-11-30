
import csv
import time

import cv2
import numpy as np
import pyzed.sl as sl

CAMERA_SERIAL = 44264443
REFERENCE_DISTANCE_M = 1.20
SAMPLES = 30
ROI_RADIUS = 5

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

image = sl.Mat()
cloud = sl.Mat()
runtime = sl.RuntimeParameters()

selected_point = None
samples = []

def mouse_callback(event, x, y, flags, userdata):
    global selected_point
    if event == cv2.EVENT_LBUTTONDOWN:
        selected_point = (x, y)
        print("Selected target pixel:", selected_point)

cv2.namedWindow("Camera 1 - Select target")
cv2.setMouseCallback("Camera 1 - Select target", mouse_callback)

print("Camera 1 opened.")
print("Click the CENTRE of the flat target surface.")
print("Keep the mouse away from edges.")
print("Press Q to quit.")

try:
    while True:
        if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
            continue

        camera.retrieve_image(image, sl.VIEW.LEFT)
        camera.retrieve_measure(cloud, sl.MEASURE.XYZRGBA)

        frame = image.get_data()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        if selected_point is not None:
            x, y = selected_point
            cv2.circle(frame, (x, y), 8, (0, 255, 0), 2)

            if len(samples) < SAMPLES:
                data = cloud.get_data()[:, :, :3]

                x1 = max(0, x - ROI_RADIUS)
                x2 = min(data.shape[1], x + ROI_RADIUS + 1)
                y1 = max(0, y - ROI_RADIUS)
                y2 = min(data.shape[0], y + ROI_RADIUS + 1)

                roi = data[y1:y2, x1:x2, :]
                points = roi.reshape(-1, 3)

                valid = np.isfinite(points).all(axis=1)
                valid &= points[:, 2] > 0
                points = points[valid]

                if len(points) >= 10:
                    samples.append(np.median(points, axis=0))
                    print(f"Collected {len(samples)}/{SAMPLES}")

        cv2.imshow("Camera 1 - Select target", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        if len(samples) >= SAMPLES:
            break

    if len(samples) == SAMPLES:
        values = np.array(samples)

        median_xyz = np.median(values, axis=0)
        mean_xyz = np.mean(values, axis=0)
        std_xyz = np.std(values, axis=0)

        depth_values = values[:, 2]
        depth_median = np.median(depth_values)
        depth_std = np.std(depth_values)
        error_cm = (depth_median - REFERENCE_DISTANCE_M) * 100

        print("\n========== CAMERA 1 RESULTS ==========")
        print("Reference distance:", REFERENCE_DISTANCE_M, "m")
        print("Median XYZ:", median_xyz, "m")
        print("Mean XYZ:", mean_xyz, "m")
        print("XYZ standard deviation:", std_xyz, "m")
        print("Median depth (Z):", depth_median, "m")
        print("Depth standard deviation:", depth_std, "m")
        print("Depth error:", error_cm, "cm")

        with open(
            "robot_integration/camera/camera1_accuracy_results_120cm.csv",
            "w",
            newline=""
        ) as f:
            writer = csv.writer(f)
            writer.writerow(["X_m", "Y_m", "Z_m"])
            writer.writerows(values)

        print("Results saved to robot_integration/camera/camera1_accuracy_results_120cm.csv")
    else:
        print("Test stopped before collecting 30 samples.")

finally:
    camera.close()
    cv2.destroyAllWindows()
