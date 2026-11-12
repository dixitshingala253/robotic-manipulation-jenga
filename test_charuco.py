import cv2

aruco = cv2.aruco

print("OpenCV version:", cv2.__version__)

dictionary = aruco.getPredefinedDictionary(
    aruco.DICT_4X4_100
)

board = aruco.CharucoBoard(
    (18, 11),
    0.021,
    0.015,
    dictionary
)

parameters = aruco.DetectorParameters()

print("Dictionary created: OK")
print("ChArUco board created: OK")
print("Detector parameters created: OK")