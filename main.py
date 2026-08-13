import os
import csv
from datetime import datetime

import cv2
import numpy as np
import face_recognition

PHOTO_DIR = "images"
LOG_FILE = "Attendance.csv"


def build_face_database(folder):
    face_vectors = []
    person_names = []

    for entry in os.listdir(folder):
        full_path = os.path.join(folder, entry)
        image = cv2.imread(full_path)
        if image is None:
            continue

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detected = face_recognition.face_encodings(rgb_image)

        if not detected:
            continue

        face_vectors.append(detected[0])
        person_names.append(os.path.splitext(entry)[0])

    return face_vectors, person_names


def log_entry(person_name):
    current_date = datetime.now().strftime("%Y-%m-%d")

    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as file:
            csv.writer(file).writerow(["Name", "Date", "Time"])

    with open(LOG_FILE, "r", newline="") as file:
        existing_rows = list(csv.reader(file))

    for row in existing_rows[1:]:
        if row[0] == person_name and row[1] == current_date:
            return

    with open(LOG_FILE, "a", newline="") as file:
        csv.writer(file).writerow([person_name, current_date, datetime.now().strftime("%H:%M:%S")])
    print(f"Logged: {person_name} @ {current_date}")


def start_recognition():
    known_vectors, known_names = build_face_database(PHOTO_DIR)
    if not known_vectors:
        print(f"No usable faces found in ./{PHOTO_DIR}.")
        return

    print(f"Loaded {len(known_names)} face profile(s): {', '.join(known_names)}")

    webcam = cv2.VideoCapture(0)
    if not webcam.isOpened():
        print("Webcam unavailable.")
        return

    print("Press 'q' to exit.")

    while True:
        captured, frame = webcam.read()
        if not captured:
            break

        resized = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        face_spots = face_recognition.face_locations(resized_rgb)
        face_vectors = face_recognition.face_encodings(resized_rgb, face_spots)

        for vector, spot in zip(face_vectors, face_spots):
            gaps = face_recognition.face_distance(known_vectors, vector)
            closest = int(np.argmin(gaps)) if len(gaps) else None

            top, right, bottom, left = [coord * 4 for coord in spot]

            if closest is not None and gaps[closest] < 0.5:
                label = known_names[closest]
                log_entry(label)
                box_color = (0, 255, 0)
            else:
                label = "Unknown"
                box_color = (0, 0, 255)

            cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
            cv2.rectangle(frame, (left, bottom - 25), (right, bottom), box_color, cv2.FILLED)
            cv2.putText(frame, label, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        cv2.imshow("Attendance - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    webcam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_recognition()
