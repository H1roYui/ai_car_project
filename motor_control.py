# -*- coding: utf-8 -*-
import sys
import threading
import time

sys.path.append('/home/pi')

try:
    from LOBOROBOT2 import LOBOROBOT, FORWARD, BACKWARD
except ImportError:
    LOBOROBOT = None
    FORWARD = 'forward'
    BACKWARD = 'backward'


class MotorController:
    """Thread-safe, I2C-resilient wrapper around LOBOROBOT motor and servo APIs."""

    def __init__(self):
        self.lock = threading.Lock()
        self._last_state = None
        self._last_cmd_time = 0.0
        self._last_servo = {}
        self._servo_timers = {}
        # Anti-brownout state tracking (soft-start + direction-change dead-time)
        self._current_dir = "stop"
        self._current_left_pwm = 0
        self._current_right_pwm = 0
        self.soft_start_enabled = True
        self.dead_time_sec = 0.12
        self.ramp_step_sec = 0.06
        self.diff_max_step_up = 6

        if LOBOROBOT:
            try:
                self.robot = LOBOROBOT()
                print("LOBOROBOT 硬體驅動成功！")
            except Exception as e:
                print(f"LOBOROBOT 初始化失敗: {e}")
                self.robot = None
        else:
            print("找不到 LOBOROBOT2 模組 (模擬模式)")
            self.robot = None

    @property
    def has_offset_drive(self):
        return bool(self.robot and hasattr(self.robot, 'move_with_offset'))

    @property
    def has_differential_drive(self):
        return bool(self.robot and hasattr(self.robot, 'MotorRun'))

    def _should_skip(self, state, min_interval=0.08, deduplicate_always=False):
        """Deduplicate identical motor commands to avoid saturating the I2C bus."""
        now = time.time()
        if state == self._last_state:
            if deduplicate_always or state == ("stop",) or (now - self._last_cmd_time) < min_interval:
                return True
        self._last_state = state
        self._last_cmd_time = now
        return False

    def _call_robot_motion(self, method_name, speed):
        fn = getattr(self.robot, method_name)
        try:
            fn(speed, 0)
        except TypeError:
            fn(speed)

    def _safe_stop_locked(self):
        if not self.robot:
            return
        try:
            self.robot.t_stop(0)
        except TypeError:
            self.robot.t_stop()
        self._current_dir = "stop"
        self._current_left_pwm = 0
        self._current_right_pwm = 0

    def _manual_drive(self, direction, method_name, speed, max_cap):
        speed = int(max(0, min(max_cap, speed)))
        with self.lock:
            if not self.robot:
                return
            if self._should_skip((direction, speed), deduplicate_always=True):
                return
            try:
                # Pause briefly before changing/reversing direction to avoid back-EMF current spike
                if self.soft_start_enabled and self._current_dir not in ("stop", direction):
                    self._safe_stop_locked()
                    time.sleep(self.dead_time_sec)

                # Two-stage soft-start from standstill to prevent battery voltage brownout
                if self.soft_start_enabled and self._current_dir == "stop" and speed > 14:
                    ramp_speed = max(12, speed // 2)
                    self._call_robot_motion(method_name, ramp_speed)
                    time.sleep(self.ramp_step_sec)

                self._call_robot_motion(method_name, speed)
                self._current_dir = direction
                self._current_left_pwm = speed
                self._current_right_pwm = speed
            except Exception as e:
                print(f"{direction.capitalize()} Error: {e}")

    def drive_differential(self, left_speed, right_speed):
        """
        Smooth forward-only 4-wheel differential drive using LOBOROBOT2.MotorRun.
        Allows either side to brake to 0 PWM on sharp/U-turns (never reverses).
        Applies upward slew-rate limiting to prevent battery brownouts.
        """
        min_pwm = 10
        max_pwm = 36

        def _to_forward_pwm(speed):
            if speed <= 2.0:
                return 0
            return int(max(min_pwm, min(max_pwm, round(speed))))

        target_left = _to_forward_pwm(left_speed)
        target_right = _to_forward_pwm(right_speed)

        with self.lock:
            if not (self.robot and hasattr(self.robot, 'MotorRun')):
                return

            if self.soft_start_enabled:
                # Limit upward PWM jump per cycle; allow immediate braking downward
                if target_left > self._current_left_pwm:
                    step_base = max(min_pwm, self._current_left_pwm + self.diff_max_step_up)
                    left_pwm = min(target_left, step_base)
                else:
                    left_pwm = target_left

                if target_right > self._current_right_pwm:
                    step_base = max(min_pwm, self._current_right_pwm + self.diff_max_step_up)
                    right_pwm = min(target_right, step_base)
                else:
                    right_pwm = target_right
            else:
                left_pwm = target_left
                right_pwm = target_right

            if self._should_skip(("diff", left_pwm, right_pwm), min_interval=0.06):
                return
            try:
                self.robot.MotorRun(0, FORWARD, left_pwm)
                self.robot.MotorRun(1, FORWARD, right_pwm)
                self.robot.MotorRun(2, FORWARD, left_pwm)
                self.robot.MotorRun(3, FORWARD, right_pwm)
                self._current_left_pwm = left_pwm
                self._current_right_pwm = right_pwm
                self._current_dir = "stop" if (left_pwm == 0 and right_pwm == 0) else "diff"
            except Exception as e:
                print(f"MotorRun I2C Error: {e}")

    def move_with_offset(self, base_speed, left_offset, right_offset, angle=0):
        with self.lock:
            if not (self.robot and hasattr(self.robot, 'move_with_offset')):
                return
            state = ("offset", int(base_speed), int(left_offset), int(right_offset), int(angle))
            if self._should_skip(state, min_interval=0.06):
                return
            try:
                self.robot.move_with_offset(
                    int(base_speed), int(left_offset), int(right_offset), int(angle)
                )
            except Exception as e:
                print(f"move_with_offset Error: {e}")

    def forward(self, speed=50):
        self._manual_drive("forward", "moveforward", speed, max_cap=35)

    def backward(self, speed=50):
        self._manual_drive("backward", "movebackward", speed, max_cap=35)

    def left(self, speed=50):
        # In-place rotation reverses 2 wheels and draws the highest current; cap lower
        self._manual_drive("left", "turnLeft", speed, max_cap=28)

    def right(self, speed=50):
        self._manual_drive("right", "turnRight", speed, max_cap=28)

    def stop(self):
        with self.lock:
            if not self.robot:
                return
            if self._should_skip(("stop",), deduplicate_always=True):
                return
            try:
                self._safe_stop_locked()
                self._last_servo.clear()
            except Exception as e:
                print(f"Stop Error: {e}")

    def _release_servo_pwm(self, channel):
        with self.lock:
            if self.robot and hasattr(self.robot, 'stop_servo_angle'):
                try:
                    self.robot.stop_servo_angle(channel)
                except Exception as e:
                    print(f"Servo Release Error: {e}")

    def set_camera_servo(self, channel, angle, t_time=0.0):
        channel = int(channel)
        angle = int(angle)
        with self.lock:
            if self._last_servo.get(channel) == angle:
                return
            if self.robot and hasattr(self.robot, 'set_servo_angle'):
                try:
                    # Pass 0 sleep so we never block I2C/Flask threads while holding lock
                    self.robot.set_servo_angle(channel, angle, 0)
                    self._last_servo[channel] = angle
                    # Release servo PWM after settling to prevent SG90 micro-jitter while driving
                    old_timer = self._servo_timers.get(channel)
                    if old_timer is not None:
                        old_timer.cancel()
                    timer = threading.Timer(0.35, self._release_servo_pwm, args=(channel,))
                    timer.daemon = True
                    self._servo_timers[channel] = timer
                    timer.start()
                except Exception as e:
                    print(f"Servo Error: {e}")
