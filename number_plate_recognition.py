import cv2
import numpy as np
import datetime
import os

# Create folders for saving results
if not os.path.exists("recordings"):
    os.makedirs("recordings")
if not os.path.exists("plates"):
    os.makedirs("plates")

# Load Haar Cascade for number plates
plate_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_russian_plate_number.xml")

# Open webcam
cap = cv2.VideoCapture(0)

# Video writer (will start when motion is detected)
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = None
recording = False

# Read first frame for motion detection
ret, frame1 = cap.read()
frame1 = cv2.resize(frame1, (640, 480))
gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
gray1 = cv2.GaussianBlur(gray1, (21, 21), 0)

while True:
    ret, frame2 = cap.read()
    if not ret:
        break
    frame2 = cv2.resize(frame2, (640, 480))
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.GaussianBlur(gray2, (21, 21), 0)

    # Motion detection
    diff = cv2.absdiff(gray1, gray2)
    thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    motion_detected = False
    for contour in contours:
        if cv2.contourArea(contour) < 5000:
            continue
        motion_detected = True
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame2, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # If motion is detected, start recording
    if motion_detected and not recording:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        video_filename = f"recordings/motion_{timestamp}.avi"
        out = cv2.VideoWriter(video_filename, fourcc, 20.0, (640, 480))
        recording = True
        print(f"[INFO] Recording started: {video_filename}")

    # If recording, write frames
    if recording:
        out.write(frame2)

    # Detect number plates
    plates = plate_cascade.detectMultiScale(frame2, 1.1, 4)
    for (x, y, w, h) in plates:
        cv2.rectangle(frame2, (x, y), (x+w, y+h), (255, 0, 0), 2)
        plate_img = frame2[y:y+h, x:x+w]

        # Save plate as screenshot
        plate_filename = f"plates/plate_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
        cv2.imwrite(plate_filename, plate_img)
        print(f"[INFO] Number plate saved: {plate_filename}")

    # Show video feed
    cv2.imshow("Motion + Number Plate Recognition", frame2)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # Update background for motion detection
    gray1 = gray2

# Release resources
cap.release()
if out:
    out.release()
cv2.destroyAllWindows()
