# -*- coding: utf-8 -*-
import cv2
import numpy as np
import time
import threading
from flask import Flask, Response, render_template_string, jsonify

try:
    import libcamera
    from picamera2 import Picamera2
except ImportError:
    libcamera = None
    Picamera2 = None

try:
    from LOBOROBOT2 import LOBOROBOT, FORWARD
except ImportError:
    LOBOROBOT = None
    FORWARD = 0

# ##################################################################
# --- 1. 關鍵參數調整區 ---
# ##################################################################

# --- 循線與視野設定 ---
WW, HH = 640, 480
TARGET_CENTER_X = WW // 2      # 目標中心 X 座標 (雙線車道對準畫面中央)
DEFAULT_LANE_WIDTH = 320       # 單邊遺失時推估的車道寬度 (px)

# --- 馬達控制 (PD 差速) ---
BASE_SPEED = 35                # 基礎前進速度 (0~100)，測試穩後可逐步調高到 50
Kp = 0.21
Kd = 0.24

# --- 影像處理 ROI ---
ROI_Y_START = int(HH * 0.50)   # 從畫面下半部開始找線 (避開遠處反光與雜景)
ROI_HEIGHT = int(HH * 0.45)    # ROI 高度 (確保不超過 HH)

# --- 木地板白膠帶抗反光參數 (HLS + 局部對比) ---
L_MIN = 180                    # HLS 亮度下限 (調高可濾除較暗的反光)
S_MAX = 55                     # HLS 飽和度上限 (調低可濾除偏黃色木地板)
GLARE_SUPPRESS = True          # 是否啟用局部背景相減 (抑制大片地板反光)
CONTRAST_THRESH = 18           # 白膠帶比周圍地板亮出的最小差值
MIN_CONTOUR_AREA = 120         # 最小有效輪廓面積 (過濾木紋雜訊點)

# --- 寬限期 ---
GRACE_PERIOD = 0.5             # 遺失雙線後維持前進的寬限秒數

# ##################################################################
# --- 2. 網頁介面 (HTML) ---
# ##################################################################

INDEX_HTML = """
<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <title>Pi5 雙白膠帶抗反光循線 (老師版架構)</title>
  <style>
    body { font-family: Arial, sans-serif; text-align: center; background-color: #f0f0f0; }
    h3 { color: #333; }
    table { margin: 0 auto; border-collapse: collapse; }
    th, td { padding: 10px; border: 1px solid #ccc; background-color: #fff; }
    img { border-radius: 8px; border: 1px solid #333; display: block; max-width: 480px; }
    .controls { margin-top: 20px; }
    button {
      font-size: 16px;
      padding: 10px 20px;
      margin: 5px;
      border: none;
      border-radius: 5px;
      cursor: pointer;
    }
    #btn-start { background-color: #4CAF50; color: white; }
    #btn-stop { background-color: #f44336; color: white; }
    #status { margin-top: 10px; font-weight: bold; }
    .info { font-size: 14px; color: #555; margin-bottom: 10px; }
  </style>
</head>
<body>
  <h3>Raspberry Pi 5 雙白膠帶抗反光循線</h3>
  <div class="info">
    視野設定：<b>ROI Y={{ roi_y }}~{{ roi_end }}</b> ｜
    目標中心 X：<b>{{ target_pos }}</b> ｜
    抗反光濾波：<b>{{ glare_mode }}</b>
  </div>

  <table>
    <tr>
      <th>原始影像</th>
      <th>偵測結果 (雙線輪廓 + 中心追蹤)</th>
    </tr>
    <tr>
      <td><img src="/live_original" alt="原始影像"></td>
      <td><img src="/live_processed" alt="處理影像"></td>
    </tr>
  </table>

  <div class="controls">
    <button id="btn-start" onclick="startExecution()">開始執行</button>
    <button id="btn-stop" onclick="stopExecution()">停止執行</button>
    <div id="status">狀態：已停止</div>
  </div>

  <script>
    async function startExecution() {
      try {
        const response = await fetch('/api/start_execution', { method: 'POST' });
        const data = await response.json();
        if (data.ok) document.getElementById('status').innerText = '狀態：正在執行...';
      } catch (e) { console.error(e); }
    }

    async function stopExecution() {
      try {
        const response = await fetch('/api/stop_execution', { method: 'POST' });
        const data = await response.json();
        if (data.ok) document.getElementById('status').innerText = '狀態：已停止';
      } catch (e) { console.error(e); }
    }
  </script>
</body>
</html>
"""

# ##################################################################
# --- 3. 全域變數與鎖 ---
# ##################################################################

running = True
execution_running = False
latest_frame = None
latest_processed_frame = None

frame_lock = threading.Lock()
processed_frame_lock = threading.Lock()
execution_lock = threading.Lock()
robot_lock = threading.Lock()

last_error = 0
line_lost_timestamp = None
est_lane_width = float(DEFAULT_LANE_WIDTH)
_last_motor_cmd = None


def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))


def build_white_mask(roi_rgb):
    """將 ROI 轉為 HLS 並結合局部背景對比，過濾淺色木地板與反光。"""
    # L 與 S 通道對 RGB / BGR 順序不變，可穩定分離高亮度低飽和白膠帶
    hls = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HLS)
    l_chan = hls[:, :, 1]
    s_chan = hls[:, :, 2]

    hls_mask = (l_chan >= L_MIN) & (s_chan <= S_MAX)

    if GLARE_SUPPRESS:
        h, w = l_chan.shape
        small_w = max(32, w // 4)
        small_h = max(24, h // 4)
        l_small = cv2.resize(l_chan, (small_w, small_h), interpolation=cv2.INTER_AREA)
        bg_small = cv2.GaussianBlur(l_small, (21, 21), 0)
        local_bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        local_diff = cv2.subtract(l_chan, local_bg)
        mask = np.where(hls_mask & (local_diff >= CONTRAST_THRESH), 255, 0).astype(np.uint8)
    else:
        mask = np.where(hls_mask, 255, 0).astype(np.uint8)

    kernel_open = np.ones((3, 3), np.uint8)
    kernel_close = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    return mask


def detect_dual_lane_center(roi_rgb):
    """使用老師的輪廓質心法，支援左右雙白膠帶與單邊遺失推估。"""
    global est_lane_width

    roi_mask = build_white_mask(roi_rgb)
    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    left_candidates = []
    right_candidates = []
    mid_x = WW // 2

    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_CONTOUR_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        # 排除橫向寬扁的地板反光或接縫 (寬遠大於高)
        if w > h * 3.0 and h < 30:
            continue
        M = cv2.moments(c)
        if M["m00"] <= 0:
            continue
        cx = int(M["m10"] / M["m00"])
        if cx < mid_x:
            left_candidates.append((area, cx, (x, y, w, h)))
        else:
            right_candidates.append((area, cx, (x, y, w, h)))

    left_best = max(left_candidates, key=lambda item: item[0]) if left_candidates else None
    right_best = max(right_candidates, key=lambda item: item[0]) if right_candidates else None

    processed_img = cv2.cvtColor(roi_mask, cv2.COLOR_GRAY2BGR)
    cv2.line(processed_img, (TARGET_CENTER_X, 0), (TARGET_CENTER_X, ROI_HEIGHT), (255, 0, 0), 1)

    cX = -1
    mode = "LOST"

    if left_best and right_best:
        _, lx, lbox = left_best
        _, rx, rbox = right_best
        width = rx - lx
        if 100 <= width <= WW - 40:
            est_lane_width = 0.85 * est_lane_width + 0.15 * width
        cX = (lx + rx) // 2
        mode = "BOTH"
        cv2.rectangle(processed_img, (lbox[0], lbox[1]), (lbox[0] + lbox[2], lbox[1] + lbox[3]), (255, 140, 0), 2)
        cv2.rectangle(processed_img, (rbox[0], rbox[1]), (rbox[0] + rbox[2], rbox[1] + rbox[3]), (0, 255, 0), 2)
    elif left_best:
        _, lx, lbox = left_best
        cX = int(clamp(lx + est_lane_width / 2.0, 0, WW - 1))
        mode = "LEFT_ONLY"
        cv2.rectangle(processed_img, (lbox[0], lbox[1]), (lbox[0] + lbox[2], lbox[1] + lbox[3]), (255, 140, 0), 2)
    elif right_best:
        _, rx, rbox = right_best
        cX = int(clamp(rx - est_lane_width / 2.0, 0, WW - 1))
        mode = "RIGHT_ONLY"
        cv2.rectangle(processed_img, (rbox[0], rbox[1]), (rbox[0] + rbox[2], rbox[1] + rbox[3]), (0, 255, 0), 2)

    if cX != -1:
        cv2.circle(processed_img, (cX, ROI_HEIGHT // 2), 6, (0, 0, 255), -1)
        err_val = cX - TARGET_CENTER_X
        cv2.putText(
            processed_img,
            f"{mode} Err:{err_val:+d} W:{int(est_lane_width)}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
    else:
        cv2.putText(
            processed_img,
            "LOST",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )

    return cX, processed_img


# ##################################################################
# --- 4. 初始化 ---
# ##################################################################

robot = None
picamera = None


def init_hardware():
    global robot, picamera, latest_processed_frame
    print("初始化中... (雙白膠帶抗反光模式)")

    if LOBOROBOT is not None:
        robot = LOBOROBOT()
        robot.t_stop(0.1)
    else:
        print("找不到 LOBOROBOT2，進入無硬體模擬模式")

    if Picamera2 is not None and libcamera is not None:
        picamera = Picamera2()
        config = picamera.create_preview_configuration(
            main={"format": "RGB888", "size": (WW, HH)},
            transform=libcamera.Transform(hflip=1, vflip=1),
        )
        picamera.configure(config)
        picamera.start()
        time.sleep(1.0)
    else:
        print("找不到 Picamera2，進入無攝影機模擬模式")

    blank_frame = np.zeros((ROI_HEIGHT, WW, 3), dtype=np.uint8)
    cv2.putText(blank_frame, "Ready", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    latest_processed_frame = blank_frame.copy()
    print("初始化完成。")


# ##################################################################
# --- 5. 背景執行緒 ---
# ##################################################################

def safe_motor_diff(left_speed, right_speed):
    global _last_motor_cmd
    cmd = ("diff", int(left_speed), int(right_speed))
    if cmd == _last_motor_cmd:
        return
    with robot_lock:
        if robot is None:
            return
        try:
            robot.MotorRun(0, FORWARD, cmd[1])
            robot.MotorRun(1, FORWARD, cmd[2])
            robot.MotorRun(2, FORWARD, cmd[1])
            robot.MotorRun(3, FORWARD, cmd[2])
            _last_motor_cmd = cmd
        except Exception as e:
            print(f"MotorRun I2C Error: {e}")


def safe_motor_forward(speed):
    global _last_motor_cmd
    cmd = ("fwd", int(speed))
    if cmd == _last_motor_cmd:
        return
    with robot_lock:
        if robot is None:
            return
        try:
            robot.move(FORWARD, cmd[1], 0)
            _last_motor_cmd = cmd
        except Exception as e:
            print(f"Move I2C Error: {e}")


def safe_motor_stop(t_time=0):
    global _last_motor_cmd
    if _last_motor_cmd == ("stop",):
        return
    with robot_lock:
        if robot is None:
            return
        try:
            robot.t_stop(t_time)
            _last_motor_cmd = ("stop",)
        except Exception as e:
            print(f"Stop I2C Error: {e}")


def capture_loop():
    global latest_frame, running
    while running:
        try:
            if picamera is not None:
                frame_rgb = picamera.capture_array()
            else:
                frame_rgb = np.zeros((HH, WW, 3), dtype=np.uint8)
                time.sleep(0.03)
            with frame_lock:
                latest_frame = frame_rgb
        except Exception as e:
            print(f"Camera capture error: {e}")
        time.sleep(0.02)


def motor_control_loop():
    global running, execution_running, latest_frame, latest_processed_frame
    global last_error, line_lost_timestamp

    while running:
        try:
            with execution_lock:
                is_active = execution_running

            with frame_lock:
                if latest_frame is None:
                    time.sleep(0.01)
                    continue
                frame_rgb = latest_frame.copy()

            # --- A. 影像處理 ---
            roi_rgb = frame_rgb[ROI_Y_START : ROI_Y_START + ROI_HEIGHT, :]
            cX, processed_img = detect_dual_lane_center(roi_rgb)

            # --- B. 視覺化 ---
            with processed_frame_lock:
                latest_processed_frame = processed_img

            # --- C. 馬達控制 ---
            if not is_active:
                safe_motor_stop(0)
                last_error = 0
                time.sleep(0.08)
                continue

            if cX != -1:
                line_lost_timestamp = None
                error = cX - TARGET_CENTER_X
                derivative = error - last_error
                turn_offset = (Kp * error) + (Kd * derivative)
                last_error = error

                left_speed = int(clamp(BASE_SPEED + turn_offset, 0, 100))
                right_speed = int(clamp(BASE_SPEED - turn_offset, 0, 100))
                safe_motor_diff(left_speed, right_speed)
            else:
                if line_lost_timestamp is None:
                    line_lost_timestamp = time.time()
                    safe_motor_forward(BASE_SPEED)
                else:
                    elapsed = time.time() - line_lost_timestamp
                    if elapsed > GRACE_PERIOD:
                        safe_motor_stop(0)
                    else:
                        safe_motor_forward(BASE_SPEED)
        except Exception as e:
            print(f"Motor loop error: {e}")

        time.sleep(0.03)

    safe_motor_stop(0.1)


# ##################################################################
# --- 6. Flask 伺服器 ---
# ##################################################################

app = Flask(__name__)


def mjpeg_generator(source_type):
    global latest_frame, latest_processed_frame
    while True:
        frame = None
        if source_type == "original":
            with frame_lock:
                if latest_frame is not None:
                    frame = latest_frame.copy()
            if frame is not None:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif source_type == "processed":
            with processed_frame_lock:
                if latest_processed_frame is not None:
                    frame = latest_processed_frame.copy()

        if frame is None:
            time.sleep(0.01)
            continue

        ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
            )
        time.sleep(0.03)


@app.route("/")
def index():
    html = INDEX_HTML.replace("{{ roi_y }}", str(ROI_Y_START))
    html = html.replace("{{ roi_end }}", str(ROI_Y_START + ROI_HEIGHT))
    html = html.replace("{{ target_pos }}", str(TARGET_CENTER_X))
    html = html.replace("{{ glare_mode }}", "開啟" if GLARE_SUPPRESS else "關閉")
    return render_template_string(html)


@app.route("/live_original")
def video_feed_original():
    return Response(
        mjpeg_generator("original"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/live_processed")
def video_feed_processed():
    return Response(
        mjpeg_generator("processed"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/start_execution", methods=["POST"])
def start_execution():
    global execution_running
    with execution_lock:
        execution_running = True
    return jsonify({"ok": True})


@app.route("/api/stop_execution", methods=["POST"])
def stop_execution():
    global execution_running
    with execution_lock:
        execution_running = False
    safe_motor_stop(0)
    return jsonify({"ok": True})


def cleanup():
    global running
    running = False
    try:
        t_camera.join(1.0)
        t_motor.join(1.0)
    except Exception:
        pass
    if robot is not None:
        robot.t_stop(0.5)
    if picamera is not None:
        picamera.stop()
    print("程式結束")


if __name__ == "__main__":
    init_hardware()
    t_camera = threading.Thread(target=capture_loop, daemon=True)
    t_motor = threading.Thread(target=motor_control_loop, daemon=True)
    t_camera.start()
    t_motor.start()

    print("啟動服務: http://0.0.0.0:5000")
    try:
        app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
    except KeyboardInterrupt:
        pass
    finally:
        cleanup()
