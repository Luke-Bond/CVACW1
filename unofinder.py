#!/usr/bin/env python3
import cv2
import numpy as np
import sys


def unofinder(filename):

    #reading in image
    #filename = "M_P1050590.JPG"
    source = cv2.imread(filename, cv2.IMREAD_COLOR)
    #converting to greyscale
    source_grey = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)


    #blurring the image
    source_blur = cv2.GaussianBlur(source_grey, (5,5), 0)
    #highlighting edges
    source_canny = cv2.Canny(source_blur, 50, 150)
    #applying morphological technique
    kernel = np.ones((3, 3), np.uint8)
    source_canny_morph = cv2.morphologyEx(source_canny, cv2.MORPH_CLOSE, kernel)
    #finding the contours
    contours, _ = cv2.findContours(source_canny_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #print(str(len(contours)))

    #defining image shape
    img_area = source_grey.shape[0] * source_grey.shape[1]
    img_height = source_grey.shape[0]
    img_width = source_grey.shape[1]
    min_area = img_area * 0.01
    max_area = img_area * 0.6

    valid_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        valid_contours.append(cnt)
    #print(str(len(valid_contours)))

    source_valid_contours = cv2.drawContours(source_grey, valid_contours, -1, (0,255,0), 3)


    #opening text file in overwrite mode
    with open("output.txt", "w") as f:
        for cnt in valid_contours:
            #center
            M = cv2.moments(cnt)

            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            ccx = round(cx / img_width, 1)
            ccy = round(cy / img_height, 1)

            #bounding box
            _, _, bw, bh = cv2.boundingRect(cnt)
            bbw = round(bw / img_width, 1)
            bbh = round(bh / img_height, 1)

            #rotated card points
            rect = cv2.minAreaRect(cnt)
            (_, _), (rw, rh), _ = rect

            short_side = min(rw, rh)
            long_side = max(rw, rh)

            crw = round(short_side / img_width, 1)
            crh = round(long_side / img_height, 1)

            angle = 0
            cardname = "unknown"

            f.write(f"{filename},{cardname},{ccx:.1f},{ccy:.1f},{bbw:.1f},{bbh:.1f},{crw:.1f},{crh:.1f},{angle:.1f}\n")


    #print(f"{filename},{cardname},{ccx:.1f},{ccy:.1f},{bbw:.1f},{bbh:.1f},{crw:.1f},{crh:.1f},{angle:.1f}\n")
    #res = np.hstack((source_canny,source_valid_contours))
    #cv2.imshow("Img 1", res)
    #cv2.waitKey(0)

    return


if __name__ == "__main__":
    filename = sys.argv[1]
    unofinder(filename)
    cv2.destroyAllWindows()
