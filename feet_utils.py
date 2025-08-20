import os
import cv2
import torch
import numpy as np

def max_contour(thresh):
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No contours found.")
    return max(contours, key=cv2.contourArea)

def crop_image(image_path):
    
    im = cv2.imread(image_path)[..., ::-1]  # Convert BGR to RGB

    # Dynamically resolve YOLO model path
    yolo_weight_path = os.path.join(os.path.dirname(__file__), 'weights/Yolo-for-foot-crop.pt')
    yolo = torch.hub.load('ultralytics/yolov5', 'custom', path=yolo_weight_path)
    results = yolo([im], size=640)
    pos = results.pandas().xyxy[0]
    

    xmin = int(pos['xmin'].iloc[0])
    xmax = int(pos['xmax'].iloc[0])
    ymin = int(pos['ymin'].iloc[0])
    ymax = int(pos['ymax'].iloc[0])

    cropped_image = im[ymin:ymax, xmin:xmax, :]
    return cropped_image

def component_finding(cropped_image):
    gray = cropped_image[:, :, 2]
    H, W = gray.shape
    gray = cv2.equalizeHist(gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    roi = gray.copy()
    roi[:H//2, :] = 0
    roi_l, roi_r = roi.copy(), roi.copy()
    roi_l[:, W//2:] = 0
    roi_r[:, :W//2] = 0

    _, thresh = cv2.threshold(roi_l, 100, 255, cv2.THRESH_BINARY)
    largest_contour = max_contour(thresh)
    x_l, y_l, w_l, h_l = cv2.boundingRect(largest_contour)

    _, thresh = cv2.threshold(roi_r, 100, 255, cv2.THRESH_BINARY)
    largest_contour = max_contour(thresh)
    x_r, y_r, w_r, h_r = cv2.boundingRect(largest_contour)

    pt1 = [x_l, y_l + h_l]
    pt2 = [x_r + w_r, y_r + h_r]
    theta = np.arctan2(pt2[1] - pt1[1], pt2[0] - pt1[0])

    rotation_matrix = cv2.getRotationMatrix2D((W // 2, H // 2), np.degrees(theta), 1)
    rotated_image = cv2.warpAffine(cropped_image, rotation_matrix, (W, H))

    new_r = rotated_image[:, :, 2]
    _, thresh = cv2.threshold(new_r, 100, 255, cv2.THRESH_BINARY)
    largest_contour = max_contour(thresh)
    x, y, w, h = cv2.boundingRect(largest_contour)

    refined_image = rotated_image[y+20:y+h, x:x+w]
    return refined_image

def get_components(image):
    temp_image = image.copy()
    roi = image[:, :, 2]
    roi = cv2.GaussianBlur(roi, (5, 5), 0)
    _, roi_bin = cv2.threshold(roi, 100, 255, cv2.THRESH_BINARY_INV)

    H, W = roi.shape
    roi_bin[:3*H//4, :] = 0
    roi_bin[:, :W//8] = 0
    roi_bin[:, 7*W//8:] = 0

    largest_contour = max_contour(roi_bin)
    x, y, w, h = cv2.boundingRect(largest_contour)
    h_arch = h
    ref_x, ref_w = x, w

    roi = image[:, :, 2]
    roi = cv2.GaussianBlur(roi, (5, 5), 0)
    _, roi_bin = cv2.threshold(roi, 130, 255, cv2.THRESH_BINARY_INV)
    roi_bin[:, :x] = 0
    roi_bin[:, x+w:] = 0
    roi_bin[4*H//5:, :] = 0

    largest_contour = max_contour(roi_bin)
    x, y, w, h = cv2.boundingRect(largest_contour)
    center_x = x + (w // 2)

    filtered_data = [row for row in largest_contour if x + 0.3*w < row[0][0] < x + w - 0.3*w]
    filtered_data = sorted(filtered_data, key=lambda pt: pt[0][1])
    contour = np.array(filtered_data)

    x, y, w, h = cv2.boundingRect(contour)
    center_x = x + (w // 2)

    if center_x > W // 2:
        slope = -h / w
        focus_x = ref_x
        y = H - y
    else:
        slope = h / w
        focus_x = ref_x + ref_w
        y = H - y - h

    intercept = y - (slope * x)
    focus_y = int(slope * focus_x + intercept)
    focus_y = H - focus_y
    if focus_y < 0:
        focus_y = -focus_y

    return h_arch, abs(slope), focus_y, W, H

def feature_extraction(image_path):
    print(f"Processing image: {image_path} ({os.path.exists(image_path)})")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    cropped_image = crop_image(image_path)
    refined_image = component_finding(cropped_image)
    return get_components(refined_image)
