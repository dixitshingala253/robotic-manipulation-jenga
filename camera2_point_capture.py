import sys
import csv
from datetime import datetime

import cv2
import numpy as np
import pyzed.sl as sl

SERIAL = 45762804
OUTPUT = "camera2_points.csv"

zed = sl.Camera()

init = sl.InitParameters()
init.set_from_serial_number(SERIAL)
init.camera_resolution = sl.RESOLUTION.HD1080
init.camera_fps = 15
init.coordinate_units = sl.UNIT.METER
init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
init.depth_mode = sl.DEPTH_MODE.PERFORMANCE

status = zed.open(init)

if status != sl.ERROR_CODE.SUCCESS:
    print("Camera 2 could not be opened:", status)
    sys.exit(1)

image = sl.Mat()
cloud = sl.Mat()
runtime = sl.RuntimeParameters()

selected_pixel = None
captured = []

def mouse_callback(event, x, y, flags, param):
    global selected_pixel
    if event == cv2.EVENT_LBUTTONDOWN:
        selected_pixel = (x, y)

def get_xyz(u, v):
    # Collect valid 3D samples in a small area around the click.
    samples = []

    for dy in range(-2, 3):
        for dx in range(-2, 3):
            px, py = u + dx, v + dy
            if px < 0 or py < 0:
                continue

            error, value = cloud.get_value(px, py)

            if error != sl.ERROR_CODE.SUCCESS:
                continue

            xyz = np.asarray(value[:3], dtype=float)

            if np.all(np.isfinite(xyz)) and abs(xyz[2]) > 0.05 and abs(xyz[2]) < 5.0:
                samples.append(xyz)

    if len(samples) < 5:
        return None

    return np.median(np.asarray(samples), axis=0)

window = "Camera 2 - Capture P1 to P8"
cv2.namedWindow(window)
cv2.setMouseCallback(window, mouse_callback)

print("Camera 2 opened:", SERIAL)
print("Click the centre of each reference point.")
print("Press S to save the selected point.")
print("Press R to restart the current selection.")
print("Press Q to finish.")

try:
    while len(captured) < 8:
        if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
            continue

        zed.retrieve_image(image, sl.VIEW.LEFT)
        zed.retrieve_measure(cloud, sl.MEASURE.XYZ)

        frame = image.get_data()
        display = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        point_id = f"P{len(captured) + 1}"

        cv2.putText(
            display,
            f"Select {point_id} | S=Save | R=Reset | Q=Finish",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        if selected_pixel is not None:
            cv2.circle(display, selected_pixel, 8, (0, 255, 0), 2)

        cv2.imshow(window, display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("r"):
            selected_pixel = None
            print("Selection reset.")

        if key == ord("s"):
            if selected_pixel is None:
                print("Click a point first.")
                continue

            u, v = selected_pixel
            xyz = get_xyz(u, v)

            if xyz is None:
                print("Invalid depth. Click the visible surface again.")
                selected_pixel = None
                continue

            x, y, z = xyz

            captured.append([
                point_id, x, y, z, u, v
            ])

            print(
                f"{point_id}: X={x:.6f}, "
                f"Y={y:.6f}, Z={z:.6f} metres"
            )

            selected_pixel = None

finally:
    if captured:
        with open(OUTPUT, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "point_id",
                "camera_x_m",
                "camera_y_m",
                "camera_z_m",
                "pixel_u",
                "pixel_v"
            ])
            writer.writerows(captured)

        print(f"\nSaved {len(captured)} points to {OUTPUT}")

    cv2.destroyAllWindows()
    zed.close()
