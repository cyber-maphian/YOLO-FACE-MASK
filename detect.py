import cv2 as cv
from ultralytics import YOLO
import time
import os


model = YOLO('best.pt')
cam = cv.VideoCapture(0)


if not os.path.exists('saved_image'):
    os.makedirs('saved_image')

while cam.isOpened():
    #start time
    start = time.time()
    #video reading
    ret,frame = cam.read()
    if not ret:
        break
    #run inference
    inf = model.track(frame,persist=True)
    boxes = inf[0].boxes
    #loop boxess
    for box in boxes:
        #get coordinate,confidence score, cls, name
        x1,y1,x2,y2 = map(int,box.xyxy[0])
        conf = box.conf[0]
        cls = box.cls[0]
        name = model.names[int(cls)]
        #draw rectangle
        cv.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)
        cv.putText(
            frame,
            f"{name},Confidence:{conf:.2f}",
            (x1,y2+10),
            cv.FONT_HERSHEY_COMPLEX_SMALL,
            1,
            (0,255,255),
            1
        )

    key = cv.waitKey(1) & 0XFF
    cv.imshow('video window',frame)

    if key == ord('q'):
        break
    elif key == ord('s'):
        timestamp = time.time()
        cv.imwrite('saved_image/img_{timestamp}.jpg',frame)
    
cam.release()
cv.destroyAllWindows()