import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    yellow_lower = np.array([20, 100, 100])
    yellow_upper = np.array([30, 255, 255])

    orange_lower = np.array([10, 100, 100])
    orange_upper = np.array([20, 255, 255])

    red_lower1 = np.array([0, 120, 100])
    red_upper1 = np.array([10, 255, 255])
    red_lower2 = np.array([170, 120, 100])
    red_upper2 = np.array([180, 255, 255])

    banana_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
    orange_mask = cv2.inRange(hsv, orange_lower, orange_upper)
    red_mask = cv2.inRange(hsv, red_lower1, red_upper1) + \
               cv2.inRange(hsv, red_lower2, red_upper2)

    masks = {
        "Banana": banana_mask,
        "Orange": orange_mask,
        "Apple": red_mask
    }

    for fruit, mask in masks.items():
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 2000:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                cv2.putText(frame, fruit, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Automated Fruit Detection and Sorting", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

#Initial project commit