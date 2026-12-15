# -*- coding: utf-8 -*-
import atexit
import csv
import datetime
import json
import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

from lane_detection import LaneDetector
from motor_control import MotorController
from pid_controller import PIDController

try:
    from picamera2 import Picamera2
except ImportError:
    Picamera2 = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
LOG_FILE = os.path.join(BASE_DIR, "car_status_log.csv")

DEFAULT_CONFIG = {
    # White-tape & anti-glare vision parameters
    "white_l_min": 70,
    "white_s_max": 100,
    "roi_top_ratio": 0.53,
    "glare_suppress": True,
    "contrast_thresh": 10,
    "morph_open_size": 5,
    "min_slope": 0.35,
    "default_lane_width": 450,
    "show_mask": False,
    # Driving & PID parameters
    "base_speed": 20,
    "kp": 0.18,
    "ki": 0.0,
    "kd": 0.12,
    "turn_threshold": 10,
    "invert_steering": False,
    "stop_on_lost": True,
    "lost_timeout": 0.8,
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception as e:
            print(f"讀取 config.json 失敗，使用預設參數: {e}")
    return cfg


app = Flask(__name__)
config_lock = threading.Lock()
current_config = load_config()

car = MotorController()
detector = LaneDetector(params=current_config)
pid = PIDController(
    Kp=current_config["kp"],
    Ki=current_config["ki"],
    Kd=current_config["kd"],
)

picam2 = None
if Picamera2 is not None:
    try:
        picam2 = Picamera2()
        cam_config = picam2.create_preview_configuration(
            main={"size": (640, 480), "format": "RGB888"}
        )
        picam2.configure(cam_config)
        picam2.start()
    except Exception as e:
        print(f"Picamera2 初始化失敗: {e}")
        picam2 = None

DEFAULT_PAN_ANGLE = 100
DEFAULT_TILT_ANGLE = 20
pan_angle = DEFAULT_PAN_ANGLE
tilt_angle = DEFAULT_TILT_ANGLE
car.set_camera_servo(10, pan_angle, 0.5)
car.set_camera_servo(9, tilt_angle, 0.5)

current_jpeg = None
current_frame_seq = 0
is_autonomous = False
current_offset = 0.0
current_steering = 0.0
current_manual_cmd = "stop"
last_lane_seen_time = time.time()
frame_cond = threading.Condition()

TARGET_FPS = 12.0
TARGET_INTERVAL = 1.0 / TARGET_FPS

last_heartbeat = time.time()
connection_lost = False
HEARTBEAT_TIMEOUT = 5.0

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Timestamp",
                "Mode",
                "Connection",
                "Command",
                "LaneMode",
                "Offset",
                "Steering",
                "CPU_Temp(C)",
            ]
        )


def get_cpu_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r", encoding="utf-8") as f:
            return f"{int(f.read().strip()) / 1000.0:.1f}"
    except Exception:
        return "0.0"


def apply_params(new_params):
    """Validate and apply vision + PID + driving parameters thread-safely."""
    with config_lock:
        if "base_speed" in new_params:
            current_config["base_speed"] = int(
                max(15, min(80, int(new_params["base_speed"])))
            )
        if "kp" in new_params:
            current_config["kp"] = round(max(0.0, min(2.0, float(new_params["kp"]))), 4)
        if "ki" in new_params:
            current_config["ki"] = round(max(0.0, min(0.5, float(new_params["ki"]))), 4)
        if "kd" in new_params:
            current_config["kd"] = round(max(0.0, min(1.0, float(new_params["kd"]))), 4)
        if "turn_threshold" in new_params:
            current_config["turn_threshold"] = float(
                max(1.0, min(40.0, float(new_params["turn_threshold"])))
            )
        if "invert_steering" in new_params:
            current_config["invert_steering"] = bool(new_params["invert_steering"])
        if "stop_on_lost" in new_params:
            current_config["stop_on_lost"] = bool(new_params["stop_on_lost"])
        if "lost_timeout" in new_params:
            current_config["lost_timeout"] = round(
                max(0.2, min(5.0, float(new_params["lost_timeout"]))), 2
            )

        detector.update_params(new_params)
        current_config.update(detector.get_params())
        pid.set_gains(
            Kp=current_config["kp"],
            Ki=current_config["ki"],
            Kd=current_config["kd"],
        )
        return dict(current_config)


def capture_bgr_frame():
    if picam2 is not None:
        frame_rgb = picam2.capture_array()
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        return cv2.flip(frame_bgr, -1)

    # Fallback placeholder frame when running without Picamera2
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(
        blank,
        "No Picamera2 (Simulation Mode)",
        (110, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (200, 200, 200),
        2,
    )
    return blank


def compute_differential_speeds(offset, steering, lane_status, cfg):
    """
    Compute (left_speed, right_speed, cmd_name) for 4-wheel forward-only differential
    drive. On sharp curves, allows the inner wheel to drop smoothly to 0 PWM
    (never reverses) while boosting the outer wheel.
    """
    base_speed = float(cfg["base_speed"])
    deadband = float(cfg["turn_threshold"])

    # Slightly slow down on single-line or curves for stability
    eff_speed = base_speed
    if lane_status.get("lane_mode") in ("left_only", "right_only"):
        eff_speed = max(18.0, eff_speed - 3.0)
    if abs(offset) > 55.0:
        slowdown = min(4.0, (abs(offset) - 55.0) * 0.05)
        eff_speed = max(18.0, eff_speed - slowdown)

    if abs(offset) < deadband:
        return eff_speed, eff_speed, "auto_diff"

    eff_steer = float(steering)
    if abs(offset) > 65.0:
        boost = (abs(offset) - 65.0) * 0.05
        eff_steer += boost if offset > 0 else -boost

    # Respect 32.0 PWM outer cap (avoids brownout) and limit sudden outer-wheel surge
    max_outer = min(32.0, max(26.0, base_speed + 7.0))

    if abs(offset) <= 95.0:
        # Normal / moderate curve: smooth forward-only differential without over-steering
        min_inner = 10.0
        max_steer = max(6.0, min(eff_speed - min_inner, max_outer - eff_speed))
        steer_lim = max(-max_steer, min(max_steer, eff_steer))
        return eff_speed + steer_lim, eff_speed - steer_lim, "auto_diff"

    # Large-angle / sharp curve (|offset| > 95px): taper inner wheel floor from 10 down
    # to 0 PWM over 95..130px (reaches 0 PWM around ~123px, never reverses) and ramp
    # outer wheel smoothly up to max_outer (32.0) for crisp tight-turn authority.
    sharp_ratio = min(1.0, (abs(offset) - 95.0) / 35.0)
    extra_sharp = (abs(offset) - 95.0) * 0.12
    eff_steer += extra_sharp if offset > 0 else -extra_sharp

    min_inner = 10.0 * (1.0 - sharp_ratio)
    steer_mag = abs(eff_steer)

    inner_speed = max(min_inner, eff_speed - steer_mag)
    outer_speed = min(max_outer, max(eff_speed + steer_mag * 0.85, eff_speed + 10.0 * sharp_ratio))

    if eff_steer >= 0:
        return outer_speed, inner_speed, "auto_sharp_r"
    return inner_speed, outer_speed, "auto_sharp_l"


def camera_and_lane_worker():
    global current_jpeg, current_frame_seq, current_offset, current_steering, is_autonomous
    global last_heartbeat, connection_lost, current_manual_cmd, last_lane_seen_time
    last_log_time = time.time()

    while True:
        loop_start = time.time()
        try:
            frame_bgr = capture_bgr_frame()
            processed_frame, offset = detector.process_frame(frame_bgr)
            lane_status = detector.last_status
            current_offset = offset

            if lane_status["lane_detected"]:
                last_lane_seen_time = time.time()

            if time.time() - last_heartbeat > HEARTBEAT_TIMEOUT:
                if not connection_lost:
                    print("[安全保護] 網頁已斷線或關閉，啟動緊急煞車！")
                    is_autonomous = False
                    current_manual_cmd = "stop"
                    car.stop()
                    pid.reset()
                    connection_lost = True
            else:
                connection_lost = False

            steering = 0.0
            if is_autonomous and not connection_lost:
                with config_lock:
                    cfg = dict(current_config)

                lost_duration = time.time() - last_lane_seen_time
                if cfg["stop_on_lost"] and lost_duration > cfg["lost_timeout"]:
                    current_manual_cmd = "auto_lost_stop"
                    car.stop()
                else:
                    steering = pid.update(offset)
                    if cfg["invert_steering"]:
                        steering = -steering

                    base_speed = cfg["base_speed"]
                    # Slightly slow down on single-line or sharp U-turns for stability
                    eff_speed = base_speed
                    if lane_status["lane_mode"] in ("left_only", "right_only"):
                        eff_speed = max(18, eff_speed - 3)
                    if abs(offset) > 55.0:
                        slowdown = min(4.0, (abs(offset) - 55.0) * 0.05)
                        eff_speed = max(18, eff_speed - slowdown)

                    if car.has_differential_drive:
                        left_spd, right_spd, cmd_name = compute_differential_speeds(
                            offset, steering, lane_status, cfg
                        )
                        current_manual_cmd = cmd_name
                        car.drive_differential(left_spd, right_spd)
                    elif car.has_offset_drive:
                        steer_int = max(-40, min(40, int(round(steering))))
                        current_manual_cmd = "auto_nav"
                        car.move_with_offset(eff_speed, steer_int, -steer_int, 0)
                    else:
                        thresh = cfg["turn_threshold"]
                        turn_speed = min(60, max(20, eff_speed))
                        if steering > thresh:
                            current_manual_cmd = "auto_right"
                            car.right(turn_speed)
                        elif steering < -thresh:
                            current_manual_cmd = "auto_left"
                            car.left(turn_speed)
                        else:
                            current_manual_cmd = "auto_forward"
                            car.forward(eff_speed)

            current_steering = steering

            current_time = time.time()
            if current_time - last_log_time >= 1.0:
                with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    mode_str = "Auto" if is_autonomous else "Manual"
                    conn_str = "Lost" if connection_lost else "OK"
                    temp_str = get_cpu_temp()
                    writer.writerow(
                        [
                            timestamp,
                            mode_str,
                            conn_str,
                            current_manual_cmd,
                            lane_status["lane_mode"],
                            round(offset, 2),
                            round(steering, 2),
                            temp_str,
                        ]
                    )
                last_log_time = current_time

            ret, buffer = cv2.imencode(
                ".jpg", processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 35]
            )
            if ret:
                jpeg_bytes = buffer.tobytes()
                with frame_cond:
                    current_jpeg = jpeg_bytes
                    current_frame_seq += 1
                    frame_cond.notify_all()
        except Exception as e:
            print(f"Vision loop error: {e}")

        elapsed = time.time() - loop_start
        sleep_time = TARGET_INTERVAL - elapsed
        if sleep_time > 0.002:
            time.sleep(sleep_time)


threading.Thread(target=camera_and_lane_worker, daemon=True).start()


def generate_frames():
    global last_heartbeat
    last_seq = -1
    last_sent = 0.0
    stream_interval = 1.0 / 14.0  # Cap web stream to ~14 FPS to avoid Wi-Fi TCP backlog
    while True:
        try:
            with frame_cond:
                if current_jpeg is None or current_frame_seq == last_seq:
                    frame_cond.wait(timeout=0.2)
                if current_jpeg is None or current_frame_seq == last_seq:
                    continue
                last_seq = current_frame_seq
                jpeg_bytes = current_jpeg
            now = time.time()
            wait_s = stream_interval - (now - last_sent)
            if wait_s > 0.005:
                time.sleep(wait_s)
            last_sent = time.time()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
            )
            last_heartbeat = time.time()
        except GeneratorExit:
            print("Client disconnected stream.")
            break
        except Exception:
            break


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/get_status")
def get_status():
    global last_heartbeat
    last_heartbeat = time.time()
    st = detector.last_status
    return jsonify(
        {
            "autonomous": is_autonomous,
            "offset": round(current_offset, 2),
            "steering": round(current_steering, 2),
            "lane_mode": st["lane_mode"],
            "lane_width": st["lane_width"],
            "fps": st["fps"],
            "latency_ms": st["latency_ms"],
            "command": current_manual_cmd,
        }
    )


@app.route("/get_params", methods=["GET"])
def get_params():
    with config_lock:
        return jsonify(dict(current_config))


@app.route("/update_params", methods=["POST"])
def update_params():
    global last_heartbeat
    last_heartbeat = time.time()
    data = request.get_json() or {}
    updated = apply_params(data)
    return jsonify({"status": "success", "params": updated})


@app.route("/save_params", methods=["POST"])
def save_params():
    global last_heartbeat
    last_heartbeat = time.time()
    with config_lock:
        snapshot = dict(current_config)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False)
    return jsonify({"status": "success", "params": snapshot})


@app.route("/reset_params", methods=["POST"])
def reset_params():
    global last_heartbeat
    last_heartbeat = time.time()
    updated = apply_params(DEFAULT_CONFIG)
    return jsonify({"status": "success", "params": updated})


@app.route("/toggle_auto", methods=["POST"])
def toggle_auto():
    global is_autonomous, last_heartbeat, current_manual_cmd, last_lane_seen_time
    last_heartbeat = time.time()
    data = request.get_json() or {}
    is_autonomous = bool(data.get("enable", False))
    pid.reset()
    if is_autonomous:
        last_lane_seen_time = time.time()
    else:
        current_manual_cmd = "stop"
        car.stop()
    return jsonify({"status": "success", "autonomous": is_autonomous})


@app.route("/control", methods=["POST"])
def control():
    global is_autonomous, last_heartbeat, current_manual_cmd
    last_heartbeat = time.time()
    if is_autonomous:
        return jsonify({"status": "ignored", "msg": "Auto mode active"})

    data = request.get_json() or {}
    command = data.get("command")
    speed = data.get("speed", 35)

    current_manual_cmd = command

    if command == "forward":
        car.forward(speed)
    elif command == "backward":
        car.backward(speed)
    elif command == "left":
        car.left(speed)
    elif command == "right":
        car.right(speed)
    elif command == "stop":
        car.stop()

    return jsonify({"status": "success", "command": command})


@app.route("/camera_control", methods=["POST"])
def camera_control():
    global pan_angle, tilt_angle, last_heartbeat
    last_heartbeat = time.time()
    data = request.get_json() or {}
    direction = data.get("direction")
    step = 5

    if direction == "cam_up":
        tilt_angle = max(15, tilt_angle - step)
        car.set_camera_servo(9, tilt_angle, 0.05)
    elif direction == "cam_down":
        tilt_angle = min(70, tilt_angle + step)
        car.set_camera_servo(9, tilt_angle, 0.05)
    elif direction == "cam_left":
        pan_angle = min(130, pan_angle + step)
        car.set_camera_servo(10, pan_angle, 0.05)
    elif direction == "cam_right":
        pan_angle = max(50, pan_angle - step)
        car.set_camera_servo(10, pan_angle, 0.05)
    elif direction == "cam_center":
        pan_angle = DEFAULT_PAN_ANGLE
        tilt_angle = DEFAULT_TILT_ANGLE
        car.set_camera_servo(10, pan_angle, 0.3)
        car.set_camera_servo(9, tilt_angle, 0.3)

    return jsonify({"status": "success", "pan": pan_angle, "tilt": tilt_angle})


atexit.register(car.stop)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
