import cv2
import numpy as np
import time
import serial
import requests
import matplotlib.pyplot as plt
import threading
from flask import Flask, render_template, jsonify, Response
from ultralytics import YOLO

# ================= TELEGRAM =================
BOT_TOKEN = "8273636933:AAGnVdqWutWYwUtUVnFphB59lcNxybXjzn8"
CHAT_ID = "-1003799622003"

def send_message_sync(text):
    try:
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
        requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=10)
    except Exception as e:
        print("Telegram message failed:", e)

def send_message(text):
    threading.Thread(target=send_message_sync, args=(text,), daemon=True).start()

def send_image_sync(image, caption):
    try:
        image_path = "cycle_image.jpg"
        cv2.imwrite(image_path, image)

        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
        with open(image_path, "rb") as img:
            requests.post(
                url,
                data={"chat_id": CHAT_ID, "caption": caption},
                files={"photo": img},
                timeout=15
            )
    except Exception as e:
        print("Telegram image failed:", e)

def send_image(image, caption):
    threading.Thread(target=send_image_sync, args=(image, caption), daemon=True).start()

# ================= YOLO =================
print("Loading YOLO model...")
model = YOLO(r"C:\Users\USER\PycharmProjects\PythonProject\runs\detect\train27\weights\best.pt")

# ================= FLASK SETUP =================
app = Flask(__name__, template_folder=r'C:\Users\USER\Desktop\F\myapp\templates', static_folder=r'C:\Users\USER\Desktop\F\myapp\static')

latest_data = {
    "counts": [0, 0, 0],
    "green_lane": 1,
    "emergency": [False, False, False]
}
latest_frames = [None, None, None]
frame_locks = [threading.Lock(), threading.Lock(), threading.Lock()]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/data')
def get_data():
    return jsonify(latest_data)

def generate_frames(cam_id):
    while True:
        with frame_locks[cam_id]:
            frame = latest_frames[cam_id]
        if frame is not None:
            ret, buffer = cv2.imencode('.jpg', frame)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.05)

@app.route('/video_feed/<int:cam_id>')
def video_feed(cam_id):
    if 0 <= cam_id <= 2:
        return Response(generate_frames(cam_id), mimetype='multipart/x-mixed-replace; boundary=frame')
    return "Invalid camera ID", 400

# ================= ARDUINO =================
try:
    arduino = serial.Serial("COM7", 9600, timeout=1)
    time.sleep(2)
    print("Arduino Connected")
except:
    arduino = None
    print("Arduino Not Connected")

# ================= CAMERA SETUP =================
print("Opening Cameras...")

cap1 = cv2.VideoCapture(3)
cap2 = cv2.VideoCapture(1)
cap3 = cv2.VideoCapture(2)

time.sleep(2)

cameras = [cap1, cap2, cap3]

for i, cap in enumerate(cameras):
    if not cap.isOpened():
        print(f"❌ Camera {i} not opened")
    else:
        print(f"✅ Camera {i} opened")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 426)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

cv2.namedWindow("AI Smart Traffic Control", cv2.WINDOW_NORMAL)

# ================= MAIN LOOP =================
def run_yolo():
    global latest_data, latest_frames
    cycle = 0
    lane1_log = []
    lane2_log = []
    lane3_log = []

    send_message("🚦 AI Smart Traffic System Started")

    while True:
        frames = []
        counts = []

        for i, cap in enumerate(cameras):
            ret, frame = cap.read()

            if not ret or frame is None:
                print(f"Camera {i} frame error")
                frame = np.zeros((240,426,3), dtype=np.uint8)
                cv2.putText(frame, f"Camera {i} Error",
                            (50,120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,(0,0,255),2)
            else:
                # Ensure every frame is strictly 426x240 to prevent hconcat crashes
                frame = cv2.resize(frame, (426, 240))

            # YOLO detection
            results = model(frame, conf=0.5, verbose=False)[0]
            car_count = 0
            emergency_detected = False

            if results.boxes is not None:
                for box in results.boxes:
                    cls = int(box.cls[0])
                    label = model.names[cls]

                    if getattr(label, 'lower', lambda: str(label).lower())() == "car":
                        car_count += 1
                        x1,y1,x2,y2 = map(int, box.xyxy[0])
                        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
                    elif getattr(label, 'lower', lambda: str(label).lower())() in ["ambulance", "fire truck", "bus"]:
                        emergency_detected = True

            cv2.putText(frame,
                        f"Lane {i+1}: {car_count} cars",
                        (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,0,255),
                        2)

            frames.append(frame)
            counts.append(car_count)

            with frame_locks[i]:
                latest_frames[i] = frame.copy()
            latest_data["emergency"][i] = emergency_detected

        latest_data["counts"] = counts
        green_lane = counts.index(max(counts)) + 1
        latest_data["green_lane"] = green_lane

        # ========== ARDUINO ==========
        if arduino:
            try:
                if arduino.in_waiting > 0:
                    msg = arduino.readline().decode().strip()

                    if msg == "READY":
                        data = f"{counts[0]} {counts[1]} {counts[2]}\n"
                        arduino.write(data.encode())
                        print("Sent to Arduino:", data)

                        cycle += 1
                        lane1_log.append(counts[0])
                        lane2_log.append(counts[1])
                        lane3_log.append(counts[2])

                        green = counts.index(max(counts)) + 1

                        # -------- TELEGRAM MESSAGE --------
                        send_message(
                            f"🚦 Cycle {cycle}\n"
                            f"Lane1: {counts[0]}\n"
                            f"Lane2: {counts[1]}\n"
                            f"Lane3: {counts[2]}\n"
                            f"🟢 Green: Lane {green}"
                        )

                        # -------- NEW FEATURE: SEND IMAGE --------
                        combined_image = cv2.hconcat(frames)
                        send_image(combined_image, f"🚦 Cycle {cycle} View")

            except Exception as e:
                print("Arduino error:", e)

        # ========== DISPLAY ==========
        try:
            combined = cv2.hconcat(frames)
            cv2.imshow("AI Smart Traffic Control", combined)
        except Exception as e:
            print("Display error:", e)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # ================= GRAPH =================
    plt.figure()
    plt.plot(lane1_log, label="Lane1")
    plt.plot(lane2_log, label="Lane2")
    plt.plot(lane3_log, label="Lane3")
    plt.legend()
    plt.xlabel("Cycle")
    plt.ylabel("Cars")
    plt.title("Traffic Density")
    plt.savefig("traffic.png")
    plt.close()

    try:
        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
            data={"chat_id": CHAT_ID},
            files={"photo": open("traffic.png","rb")}
        )
    except:
        print("Graph send failed")

    # ================= CLEANUP =================
    for cap in cameras:
        cap.release()

    if arduino:
        arduino.close()

    cv2.destroyAllWindows()


if __name__ == '__main__':
    # Run Flask in a background thread so the main thread can handle OpenCV GUI
    flask_thread = threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False), daemon=True)
    flask_thread.start()
    
    # Run the main OpenCV/YOLO loop
    run_yolo()
