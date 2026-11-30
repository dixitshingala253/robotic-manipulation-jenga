import cv2
import csv
import numpy as np
import pyzed.sl as sl
from pathlib import Path

# Camera configuration
CAMERA_SERIAL = 45762804
ROI_RADIUS = 5
MIN_VALID_POINTS = 10
NUMBER_OF_POINTS = 8

OUTPUT_FILE = Path(__file__).with_name(
    "camera2_eight_point_calibration.csv"
)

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

print("Camera 2 opened successfully.")

image = sl.Mat()
cloud = sl.Mat()
runtime = sl.RuntimeParameters()

pending_click = None
measurements = []


def mouse_callback(event, x, y, flags, userdata):
    global pending_click
    if event == cv2.EVENT_LBUTTONDOWN:
        pending_click = (x, y)


def get_3d_position(data, x, y):
    x1 = max(0, x - ROI_RADIUS)
    x2 = min(data.shape[1], x + ROI_RADIUS + 1)
    y1 = max(0, y - ROI_RADIUS)
    y2 = min(data.shape[0], y + ROI_RADIUS + 1)

    points = data[y1:y2, x1:x2, :3].reshape(-1, 3)

    valid = np.isfinite(points).all(axis=1)
    valid &= points[:, 2] > 0
    points = points[valid]

    if len(points) < MIN_VALID_POINTS:
        return None, len(points)

    return np.median(points, axis=0), len(points)


def save_measurements():
    with OUTPUT_FILE.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "point_id", "pixel_x", "pixel_y",
            "camera_x_m", "camera_y_m", "camera_z_m",
            "valid_roi_pixels"
        ])

        for point in measurements:
            x, y = point["pixel"]
            X, Y, Z = point["xyz"]

            writer.writerow([
                point["name"], x, y,
                X, Y, Z, point["valid_count"]
            ])

    print("\nCSV saved:", OUTPUT_FILE)


window_name = "Camera 2 - Eight Point Calibration"
cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(window_name, mouse_callback)

print("\nINSTRUCTIONS")
print("1. Click your first dot, then continue in your own P1-P8 order.")
print("2. Click near the centre of each marker.")
print("3. Press U to undo the last point.")
print("4. Press Q to quit.")
print("5. CSV is saved automatically after each valid measurement.")

try:
    while True:
        if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
            continue

        camera.retrieve_image(image, sl.VIEW.LEFT)
        camera.retrieve_measure(cloud, sl.MEASURE.XYZRGBA)

        frame = cv2.cvtColor(
            image.get_data(), cv2.COLOR_BGRA2BGR
        )
        data = cloud.get_data()[:, :, :3]

        if pending_click is not None:
            x, y = pending_click
            pending_click = None

            if len(measurements) >= NUMBER_OF_POINTS:
                print("All eight points are measured. Press U to undo.")
            else:
                position, valid_count = get_3d_position(data, x, y)

                if position is None:
                    print("Invalid measurement at", (x, y),
                          "- valid ROI points:", valid_count)
                    print("Please click the same dot again.")
                else:
                    point_id = f"P{len(measurements) + 1}"

                    point = {
                        "name": point_id,
                        "pixel": (x, y),
                        "xyz": position,
                        "valid_count": valid_count
                    }
                    measurements.append(point)

                    print(f"\n========== {point_id} ==========")
                    print("Pixel:", (x, y))
                    print("Camera XYZ (metres):")
                    print(f"X: {position[0]:.6f}")
                    print(f"Y: {position[1]:.6f}")
                    print(f"Z: {position[2]:.6f}")
                    print("Valid ROI points:", valid_count)

                    save_measurements()

                    if len(measurements) == NUMBER_OF_POINTS:
                        print("\nAll eight points measured.")

        for point in measurements:
            px, py = point["pixel"]
            cv2.circle(frame, (px, py), 9, (0, 255, 0), 2)
            cv2.putText(
                frame, point["name"], (px + 10, py - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 255, 0), 2
            )

        instruction = (
            "COMPLETE - Press Q"
            if len(measurements) == NUMBER_OF_POINTS
            else f"Click your next dot - {len(measurements)}/8"
        )

        cv2.putText(
            frame, instruction, (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (0, 255, 255), 2
        )

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("u"):
            if measurements:
                removed = measurements.pop()
                print("Removed:", removed["name"])
                save_measurements()
            else:
                print("No point to undo.")

finally:
    camera.close()
    cv2.destroyAllWindows()
    print("Camera closed.")
