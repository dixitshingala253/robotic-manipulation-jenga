import numpy as np
from pathlib import Path

# --------------------------------------------------
# SAVED CALIBRATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

CALIBRATION_FILE = (
    BASE_DIR
    / "robot_integration/calibration/camera1_to_franka_base.npz"
)

# Camera measurements from the latest experiment (metres)
targets = {
    "PICK BLOCK": np.array([
        0.12995563,
        0.12352954,
        0.31195270
    ]),
    "PLACE TABLE": np.array([
        0.08814201,
        0.14211464,
        0.31361014
    ])
}

# Existing pick_n_place.cpp minimum-Z check
PROGRAM_MIN_Z = 0.020

# --------------------------------------------------
# LOAD AND CHECK CALIBRATION
# --------------------------------------------------

if not CALIBRATION_FILE.exists():
    raise FileNotFoundError(CALIBRATION_FILE)

data = np.load(CALIBRATION_FILE)

R = data["R"]
t = data["t"]
T = data["T"]

if R.shape != (3, 3) or t.shape != (3,) or T.shape != (4, 4):
    raise ValueError("Unexpected calibration matrix dimensions.")

if not np.isfinite(T).all():
    raise ValueError("Calibration matrix contains invalid values.")

if not np.allclose(R.T @ R, np.eye(3), atol=1e-5):
    raise ValueError("Rotation matrix is not orthonormal.")

if not np.isclose(np.linalg.det(R), 1.0, atol=1e-5):
    raise ValueError("Rotation matrix determinant is not +1.")

print("\n========== OFFLINE TARGET CHECK ==========")
print("Calibration file:", CALIBRATION_FILE)
print("Transformation: Franka_base = R @ Camera + t")
print("No robot connection or movement is performed.")

# --------------------------------------------------
# CONVERT AND CHECK EACH TARGET
# --------------------------------------------------

for name, camera_xyz in targets.items():

    franka_xyz = R @ camera_xyz + t

    print(f"\n========== {name} ==========")

    print("Camera XYZ (m):", camera_xyz)
    print("Predicted Franka base XYZ (m):", franka_xyz)

    print("\nExisting program minimum-Z check:")
    print(f"Required Z >= {PROGRAM_MIN_Z:.3f} m")
    print(f"Predicted Z = {franka_xyz[2]:.6f} m")

    if franka_xyz[2] < PROGRAM_MIN_Z:
        print("RESULT: REJECTED by existing program minimum-Z check.")
    else:
        print("RESULT: Passes minimum-Z check only.")

    print("This result does NOT authorize robot movement.")

print("\n========== END OF OFFLINE CHECK ==========")
