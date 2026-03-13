import cv2
import numpy as np

#reading in image
source = cv2.imread('M_P1050552.JPG', cv2.IMREAD_COLOR)

#converting to greyscale
source_grey = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)

#image equalisation
source_equal = cv2.equalizeHist(source_grey)

#standard thresholding
#_, source_thresh = cv2.threshold(source_equal, 120, 255, cv2.THRESH_BINARY)

#adaptive gaussian thresholding (better than otsu and mean currently)
source_ag_thresh = cv2.adaptiveThreshold(source_equal, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 199, 5)

#adaptive mean thresholding
#source_am_thresh = cv2.adaptiveThreshold(source_equal, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 199, 5)

#otsu thresholding
#thresh_value, source_o_thresh = cv2.threshold(source_equal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

#canny edge detection
source_canny = cv2.Canny(source_ag_thresh, 30, 200)

#finding contours
contours, hierarchy = cv2.findContours(source_canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#displaying contours
source_contours = cv2.drawContours(source_grey, contours, -1, (0,255,0), 3)

res = np.hstack((source_equal,source_contours))

print(str(len(contours)))

cv2.imshow("Img 1", res)
cv2.waitKey(0)
cv2.destroyAllWindows()










#source_eq = cv2.equalizeHist(source)
#source_hsv = cv2.cvtColor(source, cv2.COLOR_BGR2HSV)
#source_rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
#img_blue_sat_light = cv2.inRange(source_hsv, (100,50,50), (140,255,255))
#masked = cv2.bitwise_and(source_rgb, source_rgb, mask = img_blue_sat_light)





