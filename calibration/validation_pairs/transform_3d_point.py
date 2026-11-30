import numpy as np
import os
import argparse

CALIBRATION_FILE = (
    "calibration/camera1_to_camera2_final_all20/"
    "camera1_to_camera2_final.npz"
)

def load_transformation():
    if not os.path.exists(CALIBRATION_FILE):
        raise FileNotFoundError(CALIBRATION_FILE)

    data = np.load(CALIBRATION_FILE)
    return data["T_C2_from_C1"]

def transform_point(point, T, direction):
    point_h = np.array(
        [point[0], point[1], point[2], 1.0],
        dtype=np.float64
    )

    if direction == "C1_TO_C2":
        result = T @ point_h
    else:
        result = np.linalg.inv(T) @ point_h

    return result[:3]

def main():
    parser = argparse.ArgumentParser(
        description="Transform a 3D point between Camera 1 and Camera 2."
    )

    parser.add_argument("x", type=float, help="X coordinate in metres")
    parser.add_argument("y", type=float, help="Y coordinate in metres")
    parser.add_argument("z", type=float, help="Z coordinate in metres")

    parser.add_argument(
        "--direction",
        choices=["C1_TO_C2", "C2_TO_C1"],
        default="C1_TO_C2"
    )

    args = parser.parse_args()

    T = load_transformation()

    point = np.array([args.x, args.y, args.z])

    result = transform_point(
        point, T, args.direction
    )

    print("\n===== 3D POINT TRANSFORMATION =====")
    print("Direction:", args.direction)
    print("Input point (metres):", point)
    print("Output point (metres):", result)
    print("Output point (millimetres):", result * 1000)

if __name__ == "__main__":
    main()
