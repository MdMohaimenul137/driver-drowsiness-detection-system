import cv2
import imutils
from imutils import face_utils
import dlib
from scipy.spatial import distance
from pygame import mixer
import sqlite3
import datetime
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
5
mixer.init()
mixer.music.load("music.wav")

def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1],eye[5])
    B = distance.euclidean(eye[2],eye[4])
    C = distance.euclidean(eye[0],eye[3])
    ear = (A+B)/(2.0*C)
    return ear

thresh = 0.25
flag = 0
frame_check = 20
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS['left_eye']
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS['right_eye']

detect = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
cap = cv2.VideoCapture(0)

conn = sqlite3.connect('ear_database.db')
cursor = conn.cursor()

query = "SELECT timestamp, average_ear FROM ear_data"
df = pd.read_sql_query(query, conn)

cursor.execute('''CREATE TABLE IF NOT EXISTS ear_data (timestamp TEXT, left_ear REAL, right_ear REAL,average_ear REAL, drowsy INT)''')
conn.commit()

while True:
    ret, frame = cap.read()
    frame = imutils.resize(frame, width=650)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    subjects = detect(gray, 0)
    
    detected_status = ""
    active_status = 0
    drowsy_status = 0
    sleeping_status = 0
    
    for subject in subjects:
        shape = predict(gray, subject)
        shape = face_utils.shape_to_np(shape)
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        leftEar = eye_aspect_ratio(leftEye)
        rightEar = eye_aspect_ratio(rightEye)
        ear = (leftEar + rightEar) / 2.0
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %I:%M:%S %p")
        cursor.execute("INSERT INTO ear_data (timestamp, left_ear, right_ear,average_ear, drowsy )VALUES (?, ?, ?, ?,?)",
                       (timestamp, leftEar, rightEar, ear, 1 if ear < thresh else 0))
        conn.commit()

        if ear < thresh:
            flag += 1
            if flag >= frame_check:
                detected_status = "Drowsy / Sleeping"
                sleeping_status += 1
                mixer.music.play()
        else:
            flag = 0
            detected_status = "Active"
            active_status += 1

    drowsy_status = len(subjects) - active_status - sleeping_status

    cv2.putText(frame, "Detector: {}".format(detected_status), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, "Active: {}".format(active_status), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, "Drowsy: {}".format(drowsy_status), (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, "Sleeping: {}".format(sleeping_status), (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

df['timestamp'] = pd.to_datetime(df['timestamp'])
df.set_index('timestamp', inplace=True)

df_hourly = df.resample('H').mean()

plt.figure(figsize=(12, 6))
sns.lineplot(x=df_hourly.index, y=df_hourly['average_ear'], color='blue')
plt.xlabel('Time')
plt.ylabel('Average Drowsiness Level')
plt.title('Driver Drowsiness Over Time')
plt.xticks(rotation=45)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %I:%M:%S %p"))
plt.tight_layout()
plt.show()
