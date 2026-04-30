import cv2
import os

def capture_from_camera():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Camera not opened")
        return None

    print("📸 Press SPACE to capture image")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("❌ Failed to grab frame")
            break

        cv2.imshow("Live Camera - Press SPACE", frame)

        key = cv2.waitKey(1)

        # SPACE key to capture
        if key == 32:
            save_path = "web/static/uploads/live.jpg"
            cv2.imwrite(save_path, frame)
            print("✅ Image captured")
            break

        # ESC to exit
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    return save_path