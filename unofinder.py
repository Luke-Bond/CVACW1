import cv2

source = cv2.imread('yellow_0.png', cv2.IMREAD_COLOR)
source_eq = cv2.equalizeHist(source)
source_hsv = cv2.cvtColor(source, cv2.COLOR_BGR2HSV)
source_rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
img_blue_sat_light = cv2.inRange(source_hsv, (100,50,50), (140,255,255))
masked = cv2.bitwise_and(source_rgb, source_rgb, mask = img_blue_sat_light)
cv2.imshow("Blue 0", source)
cv2.waitKey()