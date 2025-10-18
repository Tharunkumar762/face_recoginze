import cv2
import os

# ----- Configuration -----
IP_CAM_URL = "http://100.65.125.214:8080/video"  # Replace with your IP camera URL
NAME = "John"                    # Folder name to save images
SAVE_DIR = "tharunpy/dataset"    # Root folder (updated to match your structure)
LIMIT = 50                       # Number of face images to save
FACE_SIZE = 160                  # Resize face to this size
DISPLAY_WIDTH = 320              # Width of preview window
DISPLAY_HEIGHT = 240             # Height of preview window
CASCADE_PATH = "F:/tharunpy/haarcascade_frontalface_default.xml"  # Use full path
  # Use your own file
# --------------------------

# Create output directory
save_path = os.path.join(SAVE_DIR, NAME)
os.makedirs(save_path, exist_ok=True)

# Load Haar cascade from your local path
print(f"Loading cascade from {CASCADE_PATH}")
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    raise RuntimeError(f"Failed to load Haar cascade from {CASCADE_PATH}")

# Open IP webcam stream
cap = cv2.VideoCapture(IP_CAM_URL)
if not cap.isOpened():
    print("[ERROR] Cannot open IP webcam.")
    exit()

count = 0
print(f"[INFO] Saving {LIMIT} grayscale face images to: {save_path}")

while count < LIMIT:
    ret, frame = cap.read()
    if not ret:
        continue
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 7, minSize=(60, 60))
    
    for (x, y, w, h) in faces:
        # Draw rectangle on original frame
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
        
        # Crop and save grayscale face
        face_crop = gray[y:y + h, x:x + w]
        face_resized = cv2.resize(face_crop, (FACE_SIZE, FACE_SIZE))
        filename = os.path.join(save_path, f"{NAME}_{count:04d}.png")
        cv2.imwrite(filename, face_resized)
        print(f"[SAVED] {filename}")
        count += 1
        break  # Save only one face per frame
    
    # Resize frame only for display
    small_preview = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    cv2.imshow("IP Webcam - Face Capture (Press 'q' to quit)", small_preview)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("[INFO] Stopped by user.")
        break

cap.release()
cv2.destroyAllWindows()
print(f"[DONE] Captured {count} face images to {save_path}")
