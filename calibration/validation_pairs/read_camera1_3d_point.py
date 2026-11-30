import pyzed.sl as sl
import cv2
import numpy as np

CAMERA_SERIAL = 44264443

zed = sl.Camera()

init = sl.InitParameters()
init.set_from_serial_number(CAMERA_SERIAL)
init.camera_resolution = sl.RESOLUTION.HD1200
init.camera_fps = 15
init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
init.coordinate_units = sl.UNIT.METER
init.depth_mode = sl.DEPTH_MODE.NEURAL_LIGHT

status = zed.open(init)

if status != sl.ERROR_CODE.SUCCESS:
    print("Camera opening failed:", status)
    exit(1)

print("Camera 1 opened successfully.")

image = sl.Mat()
point_cloud = sl.Mat()
runtime = sl.RuntimeParameters()

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        err, point = point_cloud.get_value(x, y)

        if err == sl.ERROR_CODE.SUCCESS:
            xyz = np.array(point[:3], dtype=float)

            if np.all(np.isfinite(xyz)) and xyz[2] > 0:
                print("\nSelected pixel:", x, y)
                print("3D position (metres):", xyz)
                print("3D position (mm):", xyz * 1000)
            else:
                print("Invalid depth at selected pixel.")
        else:
            print("Could not retrieve 3D point.")

window = "Camera 1 - Click for 3D Point"
cv2.namedWindow(window)
cv2.setMouseCallback(window, mouse_callback)

try:
    while True:
        if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            zed.retrieve_image(image, sl.VIEW.LEFT)
            zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA)

            frame = image.get_data()
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            cv2.imshow(window, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    zed.close()
    cv2.destroyAllWindows()
