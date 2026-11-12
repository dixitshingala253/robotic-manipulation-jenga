from pathlib import Path
import cv2
from collections import Counter

image_dir = Path("calibration/original_camera_position_pairs")

files = sorted(image_dir.glob("*.png"))

print("Total PNG files:", len(files))

dimensions = Counter()
unreadable = []

for file in files:
    image = cv2.imread(str(file))

    if image is None:
        unreadable.append(file.name)
        continue

    dimensions[image.shape[:2]] += 1

print("\nImage dimensions:")
for size, count in dimensions.items():
    print(f"{size[1]} x {size[0]}: {count} images")

print("\nUnreadable images:", len(unreadable))

if unreadable:
    print(unreadable)