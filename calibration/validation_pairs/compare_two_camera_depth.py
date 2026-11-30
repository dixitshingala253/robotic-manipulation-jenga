import pyzed.sl as sl
import cv2
import numpy as np

serials = [44264443, 45762804]
names = ["CAMERA 1", "CAMERA 2"]

cameras = []
images = [sl.Mat(), sl.Mat()]
clouds = [sl.Mat(), sl.Mat()]
runtimes = [sl.RuntimeParameters(), sl.RuntimeParameters()]

try:
    for serial in serials:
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
    print("Click either camera image to read its 3D point.")
    print("Press Q to quit.")

    window = "Two Camera Depth Comparison"
    cv2.namedWindow(window)

    def mouse_callback(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if y >= 400:
            return

        camera_index = 0 if x < 640 else 1
        local_x = x if camera_index == 0 else x - 640

        # Display is 640x400; original image is 1920x1200
        px = int(local_x * 3)
        py = int(y * 3)

        err, point = clouds[camera_index].get_value(px, py)

        if err == sl.ERROR_CODE.SUCCESS:
            xyz = np.array(point[:3], dtype=float)

            if np.all(np.isfinite(xyz)) and xyz[2] > 0:
                print("\n", names[camera_index])
                print("Pixel:", px, py)
                print("XYZ (metres):", xyz)
                print("XYZ (mm):", xyz * 1000)
            else:
                print(names[camera_index], ": Invalid depth")
        else:
            print(names[camera_index], ": Could not read point")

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
            frame = cv2.resize(frame, (640, 400))

            cv2.putText(
                frame, names[i], (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0), 2
            )

            frames.append(frame)

        if len(frames) == 2:
            combined = np.hstack(frames)
            cv2.imshow(window, combined)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    for cam in cameras:
        cam.close()

    cv2.destroyAllWindows()
    print("Both cameras closed.")
