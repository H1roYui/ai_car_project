# -*- coding: utf-8 -*-
import threading
import time


class PIDController:
    """Thread-safe PID steering controller for lane following."""

    def __init__(
        self,
        Kp=0.35,
        Ki=0.005,
        Kd=0.08,
        setpoint=0.0,
        integral_limit=50.0,
        output_limit=100.0,
    ):
        self.Kp = float(Kp)
        self.Ki = float(Ki)
        self.Kd = float(Kd)
        self.setpoint = float(setpoint)
        self.integral_limit = float(integral_limit)
        self.output_limit = float(output_limit)

        self._lock = threading.Lock()
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()

    def set_gains(self, Kp=None, Ki=None, Kd=None):
        with self._lock:
            if Kp is not None:
                self.Kp = float(Kp)
            if Ki is not None:
                self.Ki = float(Ki)
            if Kd is not None:
                self.Kd = float(Kd)

    def update(self, current_offset):
        """
        Compute steering output from lane offset.
        Positive offset (lane center is to the right of image center) produces
        positive steering output (turn right).
        """
        with self._lock:
            current_time = time.time()
            dt = current_time - self.last_time
            if dt <= 0.0:
                dt = 1e-4
            elif dt > 0.2:
                # Cap dt after pauses to prevent derivative/integral spikes
                dt = 0.2

            error = float(current_offset) - self.setpoint
            self.integral += error * dt
            self.integral = max(
                -self.integral_limit, min(self.integral_limit, self.integral)
            )

            derivative = (error - self.prev_error) / dt
            output = (
                (self.Kp * error)
                + (self.Ki * self.integral)
                + (self.Kd * derivative)
            )
            output = max(-self.output_limit, min(self.output_limit, output))

            self.prev_error = error
            self.last_time = current_time
            return output

    def reset(self):
        with self._lock:
            self.prev_error = 0.0
            self.integral = 0.0
            self.last_time = time.time()
