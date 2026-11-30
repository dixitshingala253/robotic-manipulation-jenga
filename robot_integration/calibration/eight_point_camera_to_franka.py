import csv
from pathlib import Path

import numpy as np

# --------------------------------------------------
# FILE LOCATIONS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

CAMERA_FILE = (
    BASE_DIR
    / "robot_integration/camera/camera1_eight_point_calibration.csv"
)

OUTPUT_DIR = BASE_DIR / "robot_integration/calibration"

# --------------------------------------------------
# FRANKA BASE FRAME MEASUREMENTS
# P1-P8, in metres
# --------------------------------------------------

robot_points = np.array([
    [0.3326, -0.0551, -0.0079],  # P1
    [0.4257, -0.0799, -0.0067],  # P2
    [0.5321, -0.0433, -0.0054],  # P3
    [0.3719,  0.0190, -0.0077],  # P4
    [0.4442,  0.0344, -0.0071],  # P5
    [0.5745,  0.0615, -0.0050],  # P6
    [0.3513,  0.1386, -0.0081],  # P7
    [0.4440,  0.1433, -0.0075],  # P8
], dtype=float)

# --------------------------------------------------
# LOAD CAMERA POINTS
# --------------------------------------------------

camera_points = []

with open(CAMERA_FILE, newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        camera_points.append([
            float(row["camera_x_m"]),
            float(row["camera_y_m"]),
            float(row["camera_z_m"])
        ])

camera_points = np.asarray(camera_points, dtype=float)

if camera_points.shape != (8, 3):
    raise ValueError(
        f"Expected exactly 8 camera points, got {camera_points.shape}"
    )

if robot_points.shape != (8, 3):
    raise ValueError("Expected exactly 8 Franka points.")

if not np.isfinite(camera_points).all():
    raise ValueError("Camera points contain invalid values.")

# --------------------------------------------------
# KABSCH / SVD RIGID TRANSFORMATION
#
# Column-vector convention:
# p_franka = R @ p_camera + t
# --------------------------------------------------

camera_centroid = np.mean(camera_points, axis=0)
robot_centroid = np.mean(robot_points, axis=0)

camera_centered = camera_points - camera_centroid
robot_centered = robot_points - robot_centroid

H = camera_centered.T @ robot_centered

U, singular_values, Vt = np.linalg.svd(H)

correction = np.eye(3)
correction[2, 2] = np.linalg.det(Vt.T @ U.T)

R = Vt.T @ correction @ U.T

t = robot_centroid - R @ camera_centroid

# --------------------------------------------------
# TRANSFORM AND CALCULATE ERRORS
# --------------------------------------------------

predicted_robot_points = (
    R @ camera_points.T
).T + t

residual_vectors = predicted_robot_points - robot_points
errors = np.linalg.norm(residual_vectors, axis=1)

rms_error = np.sqrt(np.mean(errors ** 2))
mean_error = np.mean(errors)
max_error = np.max(errors)

# Homogeneous transformation matrix
T = np.eye(4)
T[:3, :3] = R
T[:3, 3] = t

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

matrix_file = OUTPUT_DIR / "camera1_to_franka_base.npz"
summary_file = OUTPUT_DIR / "eight_point_calibration_summary.txt"
residual_file = OUTPUT_DIR / "eight_point_calibration_residuals.csv"

np.savez(
    matrix_file,
    R=R,
    t=t,
    T=T,
    camera_points=camera_points,
    robot_points=robot_points,
    predicted_robot_points=predicted_robot_points,
    errors=errors
)

with open(residual_file, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "point_id",
        "predicted_x_m", "predicted_y_m", "predicted_z_m",
        "actual_x_m", "actual_y_m", "actual_z_m",
        "error_mm"
    ])

    for i in range(8):
        writer.writerow([
            f"P{i + 1}",
            *predicted_robot_points[i],
            *robot_points[i],
            errors[i] * 1000
        ])

with open(summary_file, "w") as file:
    file.write("EIGHT-POINT CAMERA 1 TO FRANKA BASE CALIBRATION\n\n")
    file.write("Transformation: p_base = R @ p_camera + t\n\n")
    file.write("Rotation matrix R:\n")
    file.write(np.array2string(R, precision=9))
    file.write("\n\nTranslation vector t (metres):\n")
    file.write(np.array2string(t, precision=9))
    file.write("\n\nHomogeneous transformation matrix T:\n")
    file.write(np.array2string(T, precision=9))
    file.write("\n\n")
    file.write(f"RMS fitting error: {rms_error * 1000:.4f} mm\n")
    file.write(f"Mean fitting error: {mean_error * 1000:.4f} mm\n")
    file.write(f"Maximum fitting error: {max_error * 1000:.4f} mm\n")
    file.write("\nWARNING: These are fitting errors on the same eight points.\n")
    file.write("Independent validation is still required.\n")

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n========== EIGHT-POINT CALIBRATION ==========")

print("\nRotation matrix R:")
print(R)

print("\nTranslation vector t (metres):")
print(t)

print("\nHomogeneous transformation matrix T:")
print(T)

print("\n========== POINT ERRORS ==========")

for i, error in enumerate(errors):
    print(f"P{i + 1}: {error * 1000:.3f} mm")

print("\n========== FITTING RESULTS ==========")
print(f"RMS error:     {rms_error * 1000:.4f} mm")
print(f"Mean error:    {mean_error * 1000:.4f} mm")
print(f"Maximum error: {max_error * 1000:.4f} mm")

print("\nFiles saved:")
print(matrix_file)
print(summary_file)
print(residual_file)

print("\nIMPORTANT:")
print("This is an eight-point fitting result, not independent validation.")
print("Do not use it to command Franka movement.")
