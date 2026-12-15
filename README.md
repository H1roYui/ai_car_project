# 木地板抗反光視覺巡線與差速 PID 自主駕駛系統

> 線上圖文報告（Neocities）：[https://wei1004.neocities.org/](https://wei1004.neocities.org/)

## 組員名單

| 姓名 | 學號 |
| :--- | :--- |
| 陳浩維 | `411306153` |
| 黃皇英科 | `411206259` |
| 陶氏慶玲 | `611506023` |

---

## 系統架構

```
PiCamera2 (640x480 RGB888, 180° Flip)
   │
   ▼
LaneDetector (lane_detection.py)
   ├─ HSV 白膠帶門檻 (V >= 70, S <= 100) + 1/4 降採樣局部對比相減
   ├─ 六邊形 ROI + minAreaRect 寬高與光暈過濾
   ├─ 9 層聚類防劫持滑動視窗 + 2 次多項式曲線擬合
   └─ 3 幀中值濾波 + 非對稱 EMA 回正 → 輸出 offset (px), lane_mode
   │
   ▼
PIDController (pid_controller.py)
   └─ dt 正規化微分 (dt <= 0.2s 限幅) + 抗積分飽和 (±50) → 輸出 steering
   │
   ▼
Flask 主控與差速分配 (app.py) & LOBOROBOT2 / PCA9685 (motor_control.py)
   ├─ 4 輪前向差速 (急彎內輪降為 0 PWM，絕不反轉) + 外輪上限 32 PWM
   ├─ I2C 狀態去重 (_should_skip) + 緩啟動 (+6/週期) + 換向 0.12s 死區
   ├─ 安全看門狗：網頁心跳 > 5.0s 或失線 > 0.8s 自動急停 + 1Hz 寫入 car_status_log.csv
   └─ Web 即時串流 (14 FPS MJPEG, Q=35) 與參數熱更新/儲存 (config.json)
```

---

## 專案目錄結構

```text
ai_car_project/
├── app.py                     # Flask 伺服器、主控制迴圈、差速分配與斷線看門狗
├── lane_detection.py          # 抗反光白線偵測、滑動視窗與二次多項式擬合
├── pid_controller.py          # 執行緒安全且含 dt 限幅之 PID 控制器
├── motor_control.py           # LOBOROBOT2 / PCA9685 I2C 防壓降緩啟動驅動封裝
├── auto_drive_teacher.py      # 基準版 (Baseline A) 循線範例，供 A/B 比較對照
├── config.json                # 實機調校儲存之視覺與 PID 參數
├── car_status_log.csv         # 實機 1Hz 遙測紀錄 (Timestamp, Mode, Connection, Command, ...)
├── templates/index.html       # Web 即時監控與調參介面
├── static/                    # 靜態 CSS/JS 與教學頁面
├── report/                    # 第三次作業 Neocities 報告與 A/B 實測輸出檔
│   ├── index.html
│   ├── vision_ab_glare.png
│   ├── vision_ab_curve.png
│   ├── car_status_log.csv
│   ├── vision_ab_benchmark.csv
│   └── pid_motor_benchmark.csv
└── README.md                  # 本文件（重現測試 SOP）
```

---

## 硬體與環境建置

### 1. 硬體需求
- Raspberry Pi 5（建議搭配散熱風扇與獨立馬達供電電池）
- PiCamera2 官方 CSI 鏡頭模組（安裝時若倒置，由程式進行 180° 翻轉）
- LOBOROBOT2 擴展板（PCA9685 I2C 馬達與 SG90 雙軸雲台控制）

### 2. Raspberry Pi OS 與 I2C 檢查
1. 啟用 I2C 與相機介面：
   ```bash
   sudo raspi-config   # Interface Options -> I2C -> Enable
   ```
2. 確認 PCA9685 I2C 裝置位址有正確掛載（通常為 `0x40` / `0x41`）：
   ```bash
   sudo apt-get update && sudo apt-get install -y i2c-tools python3-opencv python3-numpy python3-flask python3-picamera2
   i2cdetect -y 1
   ```
3. 確認 `/home/pi/LOBOROBOT2.py` 存在（供 `motor_control.py` 匯入）。若在一般 PC/筆電執行，系統會自動切換為「無硬體模擬模式」以執行離線測試。

---

## 依 SOP 重現 4 類測試

### 步驟一：啟動實機 Web 控制台（I2C / 馬達 / 視覺 / PID 調校）
1. 確認 Raspberry Pi 與操作端電腦連入同一 Wi-Fi（若使用手機熱點，請開啟 2.4GHz / WPA2 最大相容性模式）。
2. 啟動 Flask 伺服器：
   ```bash
   python app.py
   ```
3. 於瀏覽器開啟 `http://<樹莓派IP>:5000`。

### 步驟二：依序重現 4 類實測驗證
1. **I2C / Flask / 馬達驗證（類別一）**
   - 點擊手動控制前進/左右轉，觀察終端機無 `MotorRun I2C Error` 且雲台定位 `0.35s` 後不發出高頻抖動聲。
   - 連續切換方向（如前進 → 後退），確認中間具備 `0.12s` 停頓死區且不會觸發樹莓派壓降重啟。
2. **視覺辨識與 A/B 調參（類別二）**
   - 於控制台勾選 `顯示白線遮罩 (Debug)` 與 `啟用抗反光濾波`，將小車置於反光木地板雙白膠帶賽道。
   - 比較開啟抗反光前後之綠色遮罩純淨度，確認不會誤抓地板燈光反光；微調後點擊 `儲存設定` 寫入 `config.json`。
3. **PID 與差速控制（類別三）**
   - 將小車略偏離車道中心，點擊 `啟動自駕巡線`，觀察儀表板 `Offset`、`PID 轉向輸出` 與左右輪平順回正行為；急彎時內輪應減速至停轉而非反轉打滑。
4. **安全保護與系統效能稽核（類別四）**
   - **斷線急停測試**：於車輪運作狀態直接關閉瀏覽器分頁，等待 `5.0s`（`HEARTBEAT_TIMEOUT`），確認小車立即停止並於終端機印出 `[安全保護] 網頁已斷線或關閉，啟動緊急煞車！`。
   - **失線保護測試**：遮擋鏡頭或移出白線超過 `0.8s`（`lost_timeout`），確認指令轉為 `auto_lost_stop`。
   - **CSV 稽核**：檢查根目錄生成的 `car_status_log.csv`，確認所有 `Connection=Lost` 列之 `Command` 皆為 `stop`，且 `CPU_Temp(C)` 維持在安全區間（實測平均 `46.35°C`）。

---

## 核心可調參數參考（`app.py` `DEFAULT_CONFIG`）

| 參數名稱 | 預設值 | 說明 |
| :--- | :--- | :--- |
| `white_l_min` | `70` | 白膠帶亮度下限（HSV V 通道） |
| `white_s_max` | `100` | 白膠帶飽和度上限（過濾偏黃木地板） |
| `glare_suppress` | `True` | 啟用 1/4 降採樣局部背景相減抗反光 |
| `contrast_thresh` | `10` | 局部對比門檻（`V - local_bg`） |
| `roi_top_ratio` | `0.53` | 六邊形 ROI 上緣比例 |
| `default_lane_width` | `450` | 單線模式推估車道寬度（px） |
| `base_speed` | `20` | 自駕基礎 PWM 速度 |
| `kp` / `ki` / `kd` | `0.18 / 0.0 / 0.12` | PID 比例 / 積分 / 微分增益 |
| `turn_threshold` | `10` | 中心死區門檻（px） |
| `lost_timeout` | `0.8` | 雙線遺失後自動停車寬限秒數 |
