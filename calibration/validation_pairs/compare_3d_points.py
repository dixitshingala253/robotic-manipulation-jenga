import sys
import numpy as np

CALIBRATION_FILE = (
    "calibration/camera1_to_camera2_final_all20/"
    "camera1_to_camera2_final.npz"
)

if len(sys.argv) != 7:
    print("Usage:")
    print("pointtransform C1_X C1_Y C1_Z C2_X C2_Y C2_Z")
    sys.exit(1)

c1 = np.array([float(x) for x in sys.argv[1:4]])
c2_expected = np.array([float(x) for x in sys.argv[4:7]])

data = np.load(CALIBRATION_FILE)
T = data["T_C2_from_C1"]

c1_h = np.append(c1, 1.0)
c2_transformed = (T @ c1_h)[:3]

difference = c2_transformed - c2_expected
distance = np.linalg.norm(difference)

print("\n========== 3D TRANSFORMATION COMPARISON ==========")
print("\nCamera 2 direct measurement (EXPECTED):")
print(np.round(c2_expected, 6), "metres")
print(np.round(c2_expected * 1000, 3), "mm")

print("\nCamera 1 transformed into Camera 2:")
print(np.round(c2_transformed, 6), "metres")
print(np.round(c2_transformed * 1000, 3), "mm")

print("\nDifference (transformed - expected):")
print(np.round(difference * 1000, 3), "mm")

print("\nTotal 3D distance error:")
print(round(distance * 1000, 3), "mm")
print("\n==================================================")
