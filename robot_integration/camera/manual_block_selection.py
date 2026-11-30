import cv2
import numpy as np
import pyzed.sl as sl

# ---------------- CAMERA SETTINGS ----------------

CAMERA_SERIAL = 44264443
ROI_RADIUS = 5
MIN_VALID_POINTS = 10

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

# ---------------- SELECTION DATA ----------------

pending_click = None
selected_points = []
selection_names = ["PICK BLOCK", "PLACE DESTINATION"]


def mouse_callback(event, x, y, flags, userdata):
    global pending_click

    if event == cv2.EVENT_LBUTTONDOWN:
        pending_click = (x, y)


def get_3d_position(data, x, y):
    """Calculate median XYZ from an 11 x 11 pixel region."""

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


# ---------------- DISPLAY WINDOW ----------------

window_name = "Camera 1 - Manual Block Selection"

cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(window_name, mouse_callback)

print("\nINSTRUCTIONS")
print("1. Click the centre of the visible top surface of one block.")
print("2. Click an empty position on the table.")
print("3. Press R to reset and select again.")
print("4. Press Q to quit.")
print("\nWaiting for selections...")

try:
    while True:

        if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
            continue

        camera.retrieve_image(image, sl.VIEW.LEFT)
        camera.retrieve_measure(cloud, sl.MEASURE.XYZRGBA)

        frame = image.get_data()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        data = cloud.get_data()[:, :, :3]

        # Process a mouse click using the current point cloud
        if pending_click is not None:

            x, y = pending_click
            pending_click = None

            position, valid_count = get_3d_position(data, x, y)

            if position is None:
                print(
                    "Invalid 3D measurement at pixel",
                    (x, y),
                    "- valid points:",
                    valid_count
                )
                print("Try clicking another visible part of the surface.")

            elif len(selected_points) < 2:

                point_name = selection_names[len(selected_points)]

                selected_points.append({
                    "name": point_name,
                    "pixel": (x, y),
                    "xyz": position
                })

                print("\n==========", point_name, "==========")
                print("Image pixel:", (x, y))
                print("Camera XYZ (metres):")
                print("X:", position[0])
                print("Y:", position[1])
                print("Z:", position[2])
                print("Valid points in ROI:", valid_count)

                if len(selected_points) == 1:
                    print("\nNow click an empty position on the table.")

                else:
                    print("\nBoth positions have been measured.")
                    print("Press R to start another selection.")

        # Draw selected positions
        for index, point in enumerate(selected_points):

            px, py = point["pixel"]

            marker_color = (0, 255, 0) if index == 0 else (255, 0, 0)

            cv2.circle(frame, (px, py), 10, marker_color, 3)

            cv2.putText(
                frame,
                point["name"],
                (px + 12, py - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                marker_color,
                2
            )

        # Display current instruction
        if len(selected_points) == 0:
            instruction = "Click the centre of ONE block"
        elif len(selected_points) == 1:
            instruction = "Now click an empty table position"
        else:
            instruction = "Selection complete - Press R to reset"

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
            selected_points.clear()
            pending_click = None
            print("\nSelection reset. Click a block again.")

finally:
    camera.close()
    cv2.destroyAllWindows()
    print("Camera closed.")
