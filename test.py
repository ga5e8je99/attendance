# -*- coding: utf-8 -*-
import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import sys
import tkinter as tk
from tkinter import messagebox, ttk
import pandas as pd

print(f"Python executable: {sys.executable}")
print(f"face_recognition version: {face_recognition.__version__}")

# Function to load known faces and their encodings from folders
def load_known_faces(root_folder):
    known_face_encodings = []
    known_face_names = []

    print("\n📂 Loading known faces...")

    for person_folder in os.listdir(root_folder):
        person_path = os.path.join(root_folder, person_folder)

        if os.path.isdir(person_path):
            for filename in os.listdir(person_path):
                if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    image_path = os.path.join(person_path, filename)
                    try:
                        print(f"🖼️ Processing image: {image_path}")
                        image = face_recognition.load_image_file(image_path)
                        face_locations = face_recognition.face_locations(image, model="cnn")

                        if len(face_locations) > 0:
                            face_encoding = face_recognition.face_encodings(image, known_face_locations=face_locations)[0]
                            known_face_encodings.append(face_encoding)
                            known_face_names.append(person_folder)
                        else:
                            print(f"⚠️ Warning: No faces found in {image_path}")
                    except Exception as e:
                        print(f"❌ Error processing {image_path}: {str(e)}")

    print(f"✅ Loaded {len(known_face_encodings)} known faces.")
    return known_face_encodings, known_face_names

# Function to mark attendance
def mark_attendance(name):
    try:
        with open('attendance.csv', 'a+') as f:
            f.seek(0)
            existing_names = {line.split(',')[0] for line in f.readlines()}

            if name not in existing_names:
                now = datetime.now()
                date_string = now.strftime('%Y-%m-%d')
                time_string = now.strftime('%H:%M:%S')
                f.write(f'{name},{date_string},{time_string}\n')
                print(f"📝 Attendance marked for: {name}")
    except Exception as e:
        print(f"❌ Error marking attendance: {str(e)}")

# GUI to show attendance log
def show_attendance_gui():
    root = tk.Tk()
    root.title("Attendance Viewer")

    frame = tk.Frame(root)
    frame.pack(fill=tk.BOTH, expand=True)

    tree = ttk.Treeview(frame, columns=("Name", "Date", "Time"), show='headings')
    tree.heading("Name", text="Name")
    tree.heading("Date", text="Date")
    tree.heading("Time", text="Time")
    tree.pack(fill=tk.BOTH, expand=True)

    try:
        df = pd.read_csv("attendance.csv")
        for _, row in df.iterrows():
            tree.insert("", tk.END, values=(row["Name"], row["Date"], row["Time"]))
    except Exception as e:
        messagebox.showerror("Error", f"Could not read attendance.csv: {str(e)}")

    root.mainloop()

# Load known faces
known_faces_root = "faces"
known_face_encodings, known_face_names = load_known_faces(known_faces_root)

# Setup webcam
video_capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Create attendance file if not exists
if not os.path.exists('attendance.csv'):
    with open('attendance.csv', 'w') as f:
        f.write('Name,Date,Time\n')

print("\n📹 Starting camera... Press 'q' to quit.")

while True:
    ret, frame = video_capture.read()

    if not ret:
        print("❌ Error: Cannot read frame from camera")
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_small_frame = small_frame[:, :, ::-1]

    try:
        face_locations = face_recognition.face_locations(rgb_small_frame)

        if not face_locations:
            cv2.imshow('Face Recognition', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        face_locations = [(top*2, right*2, bottom*2, left*2) for (top, right, bottom, left) in face_locations]
        face_encodings = face_recognition.face_encodings(frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.5)
            name = "Unknown"
            color = (0, 0, 255)

            if True in matches:
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)

                if matches[best_match_index]:
                    name = known_face_names[best_match_index]
                    color = (0, 255, 0)
                    mark_attendance(name)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

        cv2.imshow('Face Recognition', frame)

    except Exception as e:
        print(f"❌ Error processing frame: {str(e)}")
        continue

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
video_capture.release()
cv2.destroyAllWindows()

# Show GUI with attendance data
show_attendance_gui()