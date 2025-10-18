import cv2
import os
import numpy as np
import smtplib
import ssl
from email.message import EmailMessage

# ---------------- CONFIGURATION ----------------
DATASET_DIR = "tharunpy/dataset"
UNKNOWN_DIR = "tharunpy/unknown"
CASCADE_PATH = "F:/tharunpy/haarcascade_frontalface_default.xml"
IP_CAM_URL = "http://100.65.125.214:8080/video"
FACE_SIZE = 160
THRESHOLD = 70
# ---------------- EMAIL CONFIG -----------------
SENDER_EMAIL = "fftharungod@gmail.com"
APP_PASSWORD = "vfiu egwr imay odpr"  # Use Gmail App Password
RECEIVER_EMAIL = "tharunkumar.v762@gmail.com"
# ------------------------------------------------

os.makedirs(UNKNOWN_DIR, exist_ok=True)

# --- Email Function ---
def send_alert_mail(image_path):
    """Send alert mail with attached unknown face image"""
    try:
        msg = EmailMessage()
        msg["Subject"] = "🚨 Unknown Person Detected!"
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECEIVER_EMAIL
        msg.set_content("An unknown person was detected by the IP webcam system. See attached image.")

        # Attach the image
        with open(image_path, "rb") as f:
            img_data = f.read()
            msg.add_attachment(img_data, maintype="image", subtype="png", filename=os.path.basename(image_path))

        # Send the mail securely
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
            server.login(SENDER_EMAIL, APP_PASSWORD)
            server.send_message(msg)
        print(f"[EMAIL SENT] Alert mail with {os.path.basename(image_path)} sent successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to send email: {e}")

# ---------------- LOAD HAAR CASCADE -------------
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    raise RuntimeError(f"Failed to load Haar cascade from {CASCADE_PATH}")

# --- STEP 1: Load Dataset and Train Recognizer ---
print("[INFO] Loading dataset...")

images, labels, label_names = [], [], []
label_id = 0

for person_name in os.listdir(DATASET_DIR):
    person_folder = os.path.join(DATASET_DIR, person_name)
    if not os.path.isdir(person_folder):
        continue

    label_names.append(person_name)
    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        images.append(img)
        labels.append(label_id)
    label_id += 1

if len(images) == 0:
    raise RuntimeError("No images found in dataset. Run face capture first!")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(images, np.array(labels))
print(f"[INFO] Training completed for {len(label_names)} person(s): {label_names}")

# --- STEP 2: Start IP Webcam for Recognition ---
cap = cv2.VideoCapture(IP_CAM_URL)
if not cap.isOpened():
    print("[ERROR] Cannot open IP webcam.")
    exit()

print("[INFO] Starting face recognition. Press 'q' to quit.")
unknown_count = 0
last_email_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 7, minSize=(60, 60))

    for (x, y, w, h) in faces:
        face_crop = gray[y:y + h, x:x + w]
        face_resized = cv2.resize(face_crop, (FACE_SIZE, FACE_SIZE))

        label_id, confidence = recognizer.predict(face_resized)

        if confidence < THRESHOLD:
            name = label_names[label_id]
            base_color = (0, 255, 0)   # Green for known
        else:
            name = "Unknown"
            base_color = (0, 0, 255)   # Red for unknown
            unknown_filename = os.path.join(UNKNOWN_DIR, f"unknown_{unknown_count:04d}.png")
            cv2.imwrite(unknown_filename, face_resized)
            print(f"[UNKNOWN SAVED] {unknown_filename}")
            unknown_count += 1

            # --- Send Email Alert ---
            send_alert_mail(unknown_filename)

        # --- Neon Glow Effect ---
        for glow in range(10, 0, -2):  # Glow layers
            alpha = glow / 12.0
            color = tuple(int(c * alpha) for c in base_color)
            cv2.rectangle(frame, (x - glow, y - glow), (x + w + glow, y + h + glow), color, 2)

        # Solid main border
        cv2.rectangle(frame, (x, y), (x + w, y + h), base_color, 4)

        # --- Larger Name Text ---
        font_scale = 1.0
        font_thickness = 3
        cv2.putText(frame, f"{name} ({int(confidence)})", (x, y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, base_color, font_thickness)

    # Show live video
    cv2.imshow("IP Webcam - Face Recognition", cv2.resize(frame, (480, 360)))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("[DONE] Face recognition stopped.")
