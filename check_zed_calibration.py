
import pyzed.sl as sl
import json
import os
import numpy as np
from datetime import datetime

SERIAL_NUMBERS = [44264443, 45762804]

OUTPUT_FILE = "zed_factory_calibration_both_cameras.json"


def camera_parameters_to_dict(cam):
    return {
        "fx": float(cam.fx),
        "fy": float(cam.fy),
        "cx": float(cam.cx),
        "cy": float(cam.cy),
        "distortion": [float(x) for x in cam.disto],
        "image_width": int(cam.image_size.width),
        "image_height": int(cam.image_size.height),
        "lens_distortion_model": str(cam.lens_distortion_model)
    }


def calibration_to_dict(calib):
    result = {
        "left_camera": camera_parameters_to_dict(calib.left_cam),
        "right_camera": camera_parameters_to_dict(calib.right_cam)
    }

    transform = calib.stereo_transform

    translation = transform.get_translation().get()
    rotation = transform.get_rotation_matrix().get()

    result["stereo_transform"] = {
        "translation_raw": np.asarray(translation).tolist(),
        "rotation_matrix": np.asarray(rotation).tolist(),
        "sdk_baseline": float(calib.get_camera_baseline())
    }

    return result


all_results = {
    "retrieval_date": datetime.now().isoformat(),
    "cameras": {}
}

for serial in SERIAL_NUMBERS:

    print("\n====================================")
    print("CAMERA SERIAL:", serial)
    print("====================================")

    zed = sl.Camera()

    init = sl.InitParameters()
    init.set_from_serial_number(serial)
    init.camera_resolution = sl.RESOLUTION.AUTO
    init.depth_mode = sl.DEPTH_MODE.NONE
    init.camera_disable_self_calib = True

    status = zed.open(init)

    if status != sl.ERROR_CODE.SUCCESS:
        print("ERROR opening camera:", serial, status)
        all_results["cameras"][str(serial)] = {
            "error": str(status)
        }
        continue

    try:
        info = zed.get_camera_information()
        config = info.camera_configuration

        camera_result = {
            "serial_number": int(info.serial_number),
            "camera_model": str(info.camera_model),
            "firmware_version": int(config.firmware_version),
            "fps": float(config.fps),
            "resolution": {
                "width": int(config.resolution.width),
                "height": int(config.resolution.height)
            },
            "rectified_calibration": calibration_to_dict(
                config.calibration_parameters
            ),
            "raw_calibration": calibration_to_dict(
                config.calibration_parameters_raw
            )
        }

        all_results["cameras"][str(serial)] = camera_result

        print("Resolution:", config.resolution.width,
              "x", config.resolution.height)
        print("FPS:", config.fps)

        print("\nRECTIFIED CALIBRATION")
        print(json.dumps(
            camera_result["rectified_calibration"], indent=2
        ))

        print("\nRAW CALIBRATION")
        print(json.dumps(
            camera_result["raw_calibration"], indent=2
        ))

    except Exception as e:
        print("ERROR reading calibration:", repr(e))
        all_results["cameras"][str(serial)] = {
            "error": repr(e)
        }

    finally:
        zed.close()


with open(OUTPUT_FILE, "w") as f:
    json.dump(all_results, f, indent=4)

print("\n====================================")
print("CALIBRATION RETRIEVAL FINISHED")
print("Saved:", os.path.abspath(OUTPUT_FILE))
print("====================================")
