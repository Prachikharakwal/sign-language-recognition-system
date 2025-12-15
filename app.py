import customtkinter as ctk
import csv
import cv2
from PIL import Image
import mediapipe as mp
from model import KeyPointClassifier
import itertools
import copy

# -------------------- Utility Functions --------------------

def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point.append([landmark_x, landmark_y])
    return landmark_point

def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)
    base_x, base_y = temp_landmark_list[0]
    for i, point in enumerate(temp_landmark_list):
        temp_landmark_list[i][0] -= base_x
        temp_landmark_list[i][1] -= base_y
    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))
    max_value = max(list(map(abs, temp_landmark_list)))
    return [x / max_value for x in temp_landmark_list]

# -------------------- Load Model and Labels --------------------

keypoint_classifier = KeyPointClassifier()
with open('model/keypoint_classifier/label.csv', encoding='utf-8-sig') as f:
    keypoint_classifier_labels = [row[0] for row in csv.reader(f)]

# -------------------- Setup CustomTkinter --------------------

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

window = ctk.CTk()
window.geometry('1080x1080')
window.title("Sign Language Recognition")

# -------------------- Global Variables --------------------

prev_sign = ""           # Last confirmed letter
current_sign = ""        # Current detected letter
sign_count = 0           # Consecutive frames same letter detected
STABILITY_THRESHOLD = 5  # Minimum frames to confirm a letter
sentence_text = ""       # Running sentence
camera_running = False

# -------------------- Initialize Video and MediaPipe --------------------

vid = cv2.VideoCapture(0)
if not vid.isOpened():
    print("Cannot open camera")
    exit()

mphands = mp.solutions.hands.Hands(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    static_image_mode=False
)
mpdrawing = mp.solutions.drawing_utils

# -------------------- Camera Loop Function --------------------

def camera_loop():
    global prev_sign, current_sign, sign_count, sentence_text, camera_running
    if not camera_running:
        return

    ret, frame = vid.read()
    if not ret:
        print("Failed to grab frame")
        video_label.after(10, camera_loop)
        return

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mphands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for lm in results.multi_hand_landmarks:
            mpdrawing.draw_landmarks(frame, lm, mp.solutions.hands.HAND_CONNECTIONS)
            landmark_list = calc_landmark_list(frame, lm)
            pre_processed_landmark_list = pre_process_landmark(landmark_list)
            hand_sign_id = keypoint_classifier(pre_processed_landmark_list)
            detected_sign = keypoint_classifier_labels[hand_sign_id]

            # ------------------ Stability Filter ------------------
            if detected_sign == current_sign:
                sign_count += 1
            else:
                current_sign = detected_sign
                sign_count = 1

            if sign_count >= STABILITY_THRESHOLD and current_sign != prev_sign:
                prev_sign = current_sign
                letter_label.configure(text=current_sign)

                # Append to sentence
                sentence_text += current_sign
                sentence_box.delete("0.0", ctk.END)
                sentence_box.insert(ctk.END, sentence_text)
                sign_count = 0  # Reset after confirming

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
    captured_image = Image.fromarray(frame)
    img = ctk.CTkImage(dark_image=captured_image, size=(340, 335))
    video_label.configure(image=img)

    video_label.after(10, camera_loop)

# -------------------- GUI Button Functions --------------------

def start_camera():
    global camera_running
    if not camera_running:
        camera_running = True
        camera_loop()

def stop_camera():
    global camera_running
    camera_running = False

def add_space():
    global sentence_text
    sentence_text += " "
    sentence_box.delete("0.0", ctk.END)
    sentence_box.insert(ctk.END, sentence_text)

def clear_sentence():
    global sentence_text
    sentence_text = ""
    sentence_box.delete("0.0", ctk.END)

# -------------------- Build GUI --------------------

# Title
title_font = ctk.CTkFont(family='Consolas', size=25, weight='bold')
title_label = ctk.CTkLabel(window, text="HAND SIGNS", font=title_font,
                           fg_color='steelblue', text_color='white', height=40)
title_label.pack(side=ctk.TOP, fill=ctk.X, pady=(10,4), padx=(10,10))

# Main Frame
main_frame = ctk.CTkFrame(window, height=770, corner_radius=8)
main_frame.pack(fill=ctk.X, padx=10, pady=(5,0))

# Left Frame - Video
left_frame = ctk.CTkFrame(main_frame, height=375, width=365)
left_frame.pack(fill=ctk.BOTH, expand=True, side=ctk.LEFT, padx=10, pady=10)

video_frame = ctk.CTkFrame(left_frame, height=340, width=365, corner_radius=12)
video_frame.pack(side=ctk.TOP, fill=ctk.BOTH, expand=True, padx=10, pady=(10,5))

video_label = ctk.CTkLabel(video_frame, text='', height=340, width=365, corner_radius=12)
video_label.pack(fill=ctk.BOTH, padx=0, pady=0)

start_button = ctk.CTkButton(left_frame, text="START", height=40, width=120,
                             corner_radius=12, command=start_camera)
start_button.pack(side=ctk.LEFT, pady=(5,10), padx=5)

stop_button = ctk.CTkButton(left_frame, text="STOP", height=40, width=120,
                            corner_radius=12, command=stop_camera)
stop_button.pack(side=ctk.LEFT, pady=(5,10), padx=5)

# Right Frame - Current Letter
right_frame = ctk.CTkFrame(main_frame, height=375)
right_frame.pack(fill=ctk.BOTH, side=ctk.LEFT, expand=True, padx=10, pady=10)

letter_font = ctk.CTkFont(family='Consolas', size=200, weight='bold')
letter_label = ctk.CTkLabel(right_frame, text='', font=letter_font,
                            fg_color='#2B2B2B', justify=ctk.CENTER)
letter_label.pack(fill=ctk.BOTH, padx=10, pady=10, expand=True)

# Bottom Frame - Sentence
bottom_frame = ctk.CTkFrame(window, height=175, corner_radius=12)
bottom_frame.pack(fill=ctk.X, expand=True, padx=10, pady=10)

sentence_box = ctk.CTkTextbox(bottom_frame, font=("Consolas", 24))
sentence_box.pack(fill=ctk.X, side=ctk.LEFT, expand=True, padx=10, pady=10)

space_btn = ctk.CTkButton(bottom_frame, text="SPACE", command=add_space)
space_btn.pack(side=ctk.LEFT, padx=5)

clear_btn = ctk.CTkButton(bottom_frame, text="CLEAR", command=clear_sentence)
clear_btn.pack(side=ctk.LEFT, padx=5)

# -------------------- Run Tkinter --------------------

window.mainloop()

# Release resources
vid.release()
mphands.close()
