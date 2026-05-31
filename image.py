from ultralytics import YOLO
import cv2

model = YOLO('../Yolo-Weights/yolov8l.pt')

results = model("Images/2.jpg", show=False)

annotated_frame = results[0].plot()

# Show using OpenCV window
cv2.imshow("YOLO Detection", annotated_frame)

# Wait until a key is pressed (THIS is the fix)
cv2.waitKey(0)

cv2.destroyAllWindows()