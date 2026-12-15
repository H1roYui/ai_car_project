# -*- coding: utf-8 -*-
from collections import deque
import threading
import time
import cv2
import numpy as np


class LaneDetector:
    """
    Dual white-tape lane detector tuned for light-colored, reflective wooden floors,
    supporting both straight lanes and curves.

    Uses HLS lightness + low-saturation filtering combined with local background
    contrast subtraction (to suppress broad wood glare), hexagonal ROI masking,
    sliding-window curve tracking, 2nd-order polynomial fitting, and single-line fallback.
    """

    DEFAULT_PARAMS = {
        "white_l_min": 70,        # HLS L minimum (0-255)
        "white_s_max": 100,       # HLS S maximum (0-255); rejects warm wood tones
        "roi_top_ratio": 0.53,    # Top of hexagonal ROI (0.25-0.85)
        "roi_bottom_ratio": 1.00, # Bottom of hexagonal ROI (flush with frame bottom)
        "glare_suppress": True,   # Local contrast filter against floor glare
        "contrast_thresh": 10,    # L - local_bg threshold when glare_suppress=True
        "morph_open_size": 5,     # Erode-then-dilate kernel size (1=off, 3/5/7/9/11)
        "min_slope": 0.35,        # Kept for config/UI compatibility
        "default_lane_width": 450,# Fallback lane width (px) for single-line mode
        "show_mask": False,       # Overlay binary white mask & sliding windows for live tuning
    }

    def __init__(self, width=640, height=480, params=None):
        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self.params = dict(self.DEFAULT_PARAMS)

        self.prev_time = time.time()
        self.last_offset = 0.0
        self.smoothed_offset = 0.0
        self.offset_history = deque(maxlen=3)
        self.estimated_lane_width = float(self.params["default_lane_width"])
        self.lost_frames = 0
        self.last_left_base = None
        self.last_right_base = None
        self.last_turn_dir = 0
        self.smooth_left_fit = None
        self.smooth_right_fit = None
        self.left_miss_frames = 0
        self.right_miss_frames = 0
        self.curve_hold_frames = 3

        self.last_status = {
            "lane_mode": "lost",
            "lane_detected": False,
            "lane_width": self.estimated_lane_width,
            "fps": 0.0,
            "latency_ms": 0.0,
            "filtered_lines": 0,
        }

        if params:
            self.update_params(params)

    def update_params(self, new_params):
        with self._lock:
            if "white_l_min" in new_params:
                self.params["white_l_min"] = int(
                    max(60, min(250, int(new_params["white_l_min"])))
                )
            if "white_s_max" in new_params:
                self.params["white_s_max"] = int(
                    max(10, min(180, int(new_params["white_s_max"])))
                )
            if "roi_top_ratio" in new_params:
                self.params["roi_top_ratio"] = float(
                    max(0.25, min(0.85, float(new_params["roi_top_ratio"])))
                )
            if "roi_bottom_ratio" in new_params:
                self.params["roi_bottom_ratio"] = float(
                    max(0.60, min(1.00, float(new_params["roi_bottom_ratio"])))
                )
            if "glare_suppress" in new_params:
                self.params["glare_suppress"] = bool(new_params["glare_suppress"])
            if "contrast_thresh" in new_params:
                self.params["contrast_thresh"] = int(
                    max(5, min(80, int(new_params["contrast_thresh"])))
                )
            if "morph_open_size" in new_params:
                k = int(max(1, min(15, int(new_params["morph_open_size"]))))
                if k > 1 and k % 2 == 0:
                    k += 1
                self.params["morph_open_size"] = k
            if "min_slope" in new_params:
                self.params["min_slope"] = float(
                    max(0.15, min(1.5, float(new_params["min_slope"])))
                )
            if "default_lane_width" in new_params:
                w = int(max(100, min(580, int(new_params["default_lane_width"]))))
                self.params["default_lane_width"] = w
                if self.last_status["lane_mode"] != "both":
                    self.estimated_lane_width = float(w)
            if "show_mask" in new_params:
                self.params["show_mask"] = bool(new_params["show_mask"])

    def get_params(self):
        with self._lock:
            return dict(self.params)

    @staticmethod
    def _eval_poly(coeffs, y):
        a, b, c = coeffs
        return a * (y ** 2) + b * y + c

    def _build_white_mask(self, frame, params):
        """Extract white/cream tape mask using HSV + local contrast to avoid HLS bright-S blowup."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        s_chan = hsv[:, :, 1]
        v_chan = hsv[:, :, 2]

        # HSV white/off-white selection: stable low saturation even when tape is very bright
        color_mask = (v_chan >= params["white_l_min"]) & (s_chan <= params["white_s_max"])

        if params["glare_suppress"]:
            # Fast downscaled Gaussian background estimate to suppress wide specular glare
            h, w = v_chan.shape
            small_w = max(32, w // 4)
            small_h = max(24, h // 4)
            v_small = cv2.resize(v_chan, (small_w, small_h), interpolation=cv2.INTER_AREA)
            bg_small = cv2.GaussianBlur(v_small, (21, 21), 0)
            local_bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
            local_diff = cv2.subtract(v_chan, local_bg)
            contrast_mask = local_diff >= params["contrast_thresh"]
            mask = np.where(color_mask & contrast_mask, 255, 0).astype(np.uint8)
        else:
            mask = np.where(color_mask, 255, 0).astype(np.uint8)

        # Shrink (erode) then enlarge (dilate) to remove glare speckles while preserving tape
        open_size = int(params.get("morph_open_size", 5))
        if open_size >= 3:
            kernel_open = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (open_size, open_size)
            )
            mask = cv2.erode(mask, kernel_open, iterations=1)
            mask = cv2.dilate(mask, kernel_open, iterations=1)

        # Bridge minor tape breaks
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        return mask

    @staticmethod
    def _filter_tape_components(binary_roi, sub_frame=None, above_band=None):
        """
        Keep only connected components whose geometry resembles a slender lane-tape
        ribbon (at any angle, including sweeping sharp curves), rejecting wide glare
        blobs, walls, tiny vibration speckles, and overhead specular glare streaks
        entering the top edge of the ROI.
        """
        sub_h, w = binary_roi.shape
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_roi, connectivity=8
        )
        if num_labels <= 1:
            return binary_roi

        sub_hsv = cv2.cvtColor(sub_frame, cv2.COLOR_BGR2HSV) if sub_frame is not None else None
        above_hsv = (
            cv2.cvtColor(above_band, cv2.COLOR_BGR2HSV)
            if (above_band is not None and above_band.size > 0)
            else None
        )

        filtered = np.zeros_like(binary_roi)
        min_area = 70

        for label_id in range(1, num_labels):
            bx = int(stats[label_id, cv2.CC_STAT_LEFT])
            by = int(stats[label_id, cv2.CC_STAT_TOP])
            bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
            area = int(stats[label_id, cv2.CC_STAT_AREA])

            if area < min_area or max(bw, bh) < 16:
                continue

            comp_mask = labels[by : by + bh, bx : bx + bw] == label_id

            # Rotation-invariant ribbon thickness & elongation check via minAreaRect:
            # Accurately measures true width/length at any angle (vertical, diagonal,
            # or horizontal U-turn tape) while rejecting wide or compact glare spots.
            c_ys, c_xs = np.nonzero(comp_mask)
            if c_xs.size < min_area:
                continue
            pts = np.column_stack((c_xs, c_ys)).astype(np.float32)
            _, (rw, rh), _ = cv2.minAreaRect(pts)
            minor_dim = float(min(rw, rh))
            major_dim = float(max(rw, rh))
            rect_area = max(1.0, float(rw * rh))
            fill_ratio = float(area) / rect_area
            aspect = major_dim / max(1.0, minor_dim)
            touches_bottom = (by + bh) >= (sub_h - 10)

            # Reject wide solid glare patches / walls, while preserving curved tape arcs
            # (curved ribbons have low fill_ratio inside their minAreaRect)
            if minor_dim > 42.0 and fill_ratio >= 0.42:
                continue
            thick_x = area / float(max(1, bh))
            thick_y = area / float(max(1, bw))
            if min(thick_x, thick_y) > 42.0:
                continue
            # Reject floating small compact blobs (floor reflection spots), but never
            # drop short end-of-track lane stubs touching the bottom of the ROI
            if not touches_bottom and major_dim < 48.0 and aspect < 1.65:
                continue

            # Reject overhead-light specular glare stubs floating at the top edge of ROI
            if by <= 12 and (by + bh) < int(sub_h * 0.55) and bw < int(w * 0.30):
                is_specular = False
                if sub_hsv is not None:
                    v_vals = sub_hsv[by : by + bh, bx : bx + bw, 2][comp_mask]
                    s_vals = sub_hsv[by : by + bh, bx : bx + bw, 1][comp_mask]
                    if v_vals.size > 0:
                        if float(np.mean(v_vals)) >= 232.0 and float(np.mean(s_vals)) <= 45.0:
                            is_specular = True
                if not is_specular and above_hsv is not None:
                    ax0 = max(0, bx - 6)
                    ax1 = min(w, bx + bw + 6)
                    if ax1 > ax0:
                        av = above_hsv[:, ax0:ax1, 2]
                        asat = above_hsv[:, ax0:ax1, 1]
                        bright_ratio = float(np.mean((av >= 235) & (asat <= 45)))
                        if bright_ratio >= 0.12:
                            is_specular = True
                if is_specular:
                    continue

            # Full-ROI specular glare spot rejection: only reject floating, short,
            # clipped-white patches that ALSO look like glare (compact shape or
            # surrounded by a bright glare halo), preserving crisp bright tape segments.
            if (
                sub_hsv is not None
                and not touches_bottom
                and max(bw, bh) < int(sub_h * 0.45)
            ):
                v_vals = sub_hsv[by : by + bh, bx : bx + bw, 2][comp_mask]
                s_vals = sub_hsv[by : by + bh, bx : bx + bw, 1][comp_mask]
                if v_vals.size > 0:
                    mean_v = float(np.mean(v_vals))
                    mean_s = float(np.mean(s_vals))
                    if mean_v >= 232.0 and mean_s <= 38.0:
                        clipped_ratio = float(np.mean(v_vals >= 248))
                        # Check 6px outer ring for soft specular glare halo
                        pad = 6
                        rx0 = max(0, bx - pad)
                        ry0 = max(0, by - pad)
                        rx1 = min(w, bx + bw + pad)
                        ry1 = min(sub_h, by + bh + pad)
                        ring_mask = labels[ry0:ry1, rx0:rx1] != label_id
                        ring_v_vals = sub_hsv[ry0:ry1, rx0:rx1, 2][ring_mask]
                        has_halo = False
                        if ring_v_vals.size > 0:
                            ring_v = float(np.mean(ring_v_vals))
                            if ring_v >= 190.0 and (mean_v - ring_v) < 32.0:
                                has_halo = True
                        if has_halo or (clipped_ratio >= 0.35 and aspect < 2.2):
                            continue

            filtered[labels == label_id] = 255

        return filtered

    def _find_lane_bases(self, binary_roi):
        """Find starting X positions at the bottom of the ROI for left and right lanes."""
        sub_h, w = binary_roi.shape
        mid_x = w // 2
        min_sep = max(70, int(self.estimated_lane_width * 0.40))

        # Use bottom 50% for stable base detection; fall back to full ROI if sparse
        bottom_band = binary_roi[sub_h // 2 :, :]
        raw_hist = np.sum(bottom_band > 0, axis=0).astype(np.float32)
        kernel = np.ones(15, dtype=np.float32) / 15.0
        hist = np.convolve(raw_hist, kernel, mode="same")
        min_peak = 2.0

        if float(np.max(hist)) < min_peak:
            raw_hist = np.sum(binary_roi > 0, axis=0).astype(np.float32)
            hist = np.convolve(raw_hist, kernel, mode="same")
            if float(np.max(hist)) < min_peak:
                return None, None

        # Prefer peaks near previous frame's bases to resist 1-frame vibration hijacks
        search_r = 95
        left_base = None
        right_base = None
        if self.lost_frames < 5:
            if self.last_left_base is not None:
                lo = max(0, int(self.last_left_base) - search_r)
                hi = min(w, int(self.last_left_base) + search_r + 1)
                if hi > lo and float(np.max(hist[lo:hi])) >= min_peak:
                    left_base = int(np.argmax(hist[lo:hi]) + lo)
            if self.last_right_base is not None:
                lo = max(0, int(self.last_right_base) - search_r)
                hi = min(w, int(self.last_right_base) + search_r + 1)
                if hi > lo and float(np.max(hist[lo:hi])) >= min_peak:
                    right_base = int(np.argmax(hist[lo:hi]) + lo)

        # Mask out regions already claimed by temporal tracking so one tape
        # crossing mid_x is never grabbed as both left and right
        fallback_hist = hist.copy()
        if left_base is not None:
            lo = max(0, left_base - min_sep)
            hi = min(w, left_base + min_sep + 1)
            fallback_hist[lo:hi] = 0.0
        if right_base is not None:
            lo = max(0, right_base - min_sep)
            hi = min(w, right_base + min_sep + 1)
            fallback_hist[lo:hi] = 0.0

        left_val = float(np.max(fallback_hist[:mid_x])) if mid_x > 0 else 0.0
        right_val = float(np.max(fallback_hist[mid_x:])) if mid_x < w else 0.0

        if left_base is None and left_val >= min_peak:
            left_base = int(np.argmax(fallback_hist[:mid_x]))
        if right_base is None and right_val >= min_peak:
            right_base = int(np.argmax(fallback_hist[mid_x:]) + mid_x)

        # If both peaks are too close around mid_x, treat as a single lane
        if left_base is not None and right_base is not None:
            if (right_base - left_base) < min_sep:
                peak_x = left_base if hist[left_base] >= hist[right_base] else right_base
                left_base, right_base = self._classify_single_base(peak_x, mid_x)

        # If only one side was found, check if a second distinct peak exists on the same half
        # (happens when both lanes shift heavily during sharp curves)
        if (left_base is None) ^ (right_base is None):
            anchor = left_base if left_base is not None else right_base
            masked_hist = hist.copy()
            lo = max(0, anchor - min_sep)
            hi = min(w, anchor + min_sep + 1)
            masked_hist[lo:hi] = 0.0
            second_val = float(np.max(masked_hist))
            if second_val >= min_peak:
                second_x = int(np.argmax(masked_hist))
                if second_x < anchor:
                    left_base, right_base = second_x, anchor
                else:
                    left_base, right_base = anchor, second_x

        return left_base, right_base

    def _classify_single_base(self, peak_x, mid_x):
        """Classify a single detected base as left or right using temporal continuity."""
        prev_mode = self.last_status.get("lane_mode", "lost")
        if prev_mode == "left_only" and self.last_left_base is not None:
            if abs(peak_x - self.last_left_base) <= 140:
                return peak_x, None
        if prev_mode == "right_only" and self.last_right_base is not None:
            if abs(peak_x - self.last_right_base) <= 140:
                return None, peak_x

        if self.last_left_base is not None and self.last_right_base is not None:
            d_left = abs(peak_x - self.last_left_base)
            d_right = abs(peak_x - self.last_right_base)
            if abs(d_left - d_right) > 25:
                return (peak_x, None) if d_left < d_right else (None, peak_x)
        elif self.last_left_base is not None and abs(peak_x - self.last_left_base) <= 130:
            return peak_x, None
        elif self.last_right_base is not None and abs(peak_x - self.last_right_base) <= 130:
            return None, peak_x
        return (peak_x, None) if peak_x < mid_x else (None, peak_x)

    @staticmethod
    def _pick_window_cluster(patch, x_low, y_low, y_top, pred_x, min_pix, max_jump):
        """
        Split a sliding-window patch into horizontal clusters separated by >= 8px gaps
        and pick the cluster closest to pred_x. Prevents a bright glare dot sitting
        beside the tape inside the same 180px window from pulling mean_x off the lane.
        """
        col_counts = np.sum(patch > 0, axis=0)
        nz_cols = np.nonzero(col_counts)[0]
        if nz_cols.size == 0:
            return None

        # Group non-zero columns into clusters (gap >= 8px starts a new cluster)
        breaks = np.where(np.diff(nz_cols) >= 8)[0]
        starts = np.concatenate(([0], breaks + 1))
        ends = np.concatenate((breaks, [nz_cols.size - 1]))

        best = None
        best_dist = float("inf")
        for s_idx, e_idx in zip(starts, ends):
            c0 = int(nz_cols[s_idx])
            c1 = int(nz_cols[e_idx]) + 1
            sub = patch[:, c0:c1]
            sy, sx = np.nonzero(sub)
            pix = int(sx.size)
            if pix < min_pix:
                continue
            cx = float(x_low + c0 + np.mean(sx))
            cy = float(y_low + np.mean(sy)) + y_top
            dist = abs(cx - pred_x)
            if dist <= max_jump and (dist < best_dist - 1.0 or (abs(dist - best_dist) <= 1.0 and best is not None and pix > best[2])):
                best_dist = dist
                best = (cx, cy, pix)
        return best

    def _track_sliding_windows(self, binary_roi, left_base, right_base, y_top):
        """
        Track left and right lane curves upward from the ROI bottom using sliding windows.
        Tracks both sides level-by-level with a dynamic midpoint split so they never merge,
        and selects the horizontal cluster closest to the predicted trajectory.
        """
        sub_h, w = binary_roi.shape
        n_windows = 9
        win_h = max(1, sub_h // n_windows)
        margin = 90
        min_pix = 12

        left_cur = float(left_base) if left_base is not None else None
        right_cur = float(right_base) if right_base is not None else None
        left_dx = 0.0
        right_dx = 0.0
        left_gap = 0
        right_gap = 0
        max_gap = 2  # Stop tracking if >2 consecutive empty windows after finding tape

        left_pts = []
        right_pts = []
        left_pix = 0
        right_pix = 0
        debug_boxes = []

        for win in range(n_windows):
            y_low = max(0, sub_h - (win + 1) * win_h)
            y_high = sub_h - win * win_h
            if y_high <= y_low:
                continue

            # Dynamic horizontal barrier so left & right windows cannot steal each other's tape
            split_x = None
            if left_cur is not None and right_cur is not None and right_cur > left_cur:
                split_x = int((left_cur + right_cur) * 0.5)

            if left_cur is not None:
                x_low = max(0, int(left_cur - margin))
                x_high = min(w, int(left_cur + margin))
                if split_x is not None:
                    x_high = min(x_high, split_x)
                if x_high > x_low:
                    patch = binary_roi[y_low:y_high, x_low:x_high]
                    debug_boxes.append((x_low, y_low + y_top, x_high, y_high + y_top, "L"))
                    pred_x = left_cur + left_dx
                    max_jump = 85.0 if not left_pts else 60.0
                    picked = self._pick_window_cluster(
                        patch, x_low, y_low, y_top, pred_x, min_pix, max_jump
                    )
                    if picked is not None:
                        mean_x, mean_y, pix = picked
                        step = max(-margin * 0.85, min(margin * 0.85, mean_x - left_cur))
                        left_dx = 0.6 * step + 0.4 * left_dx
                        left_cur = mean_x
                        left_pts.append((mean_x, mean_y))
                        left_pix += pix
                        left_gap = 0
                    else:
                        if left_pts:
                            left_gap += 1
                            if left_gap > max_gap:
                                left_cur = None
                            else:
                                left_cur = max(0.0, min(float(w - 1), left_cur + left_dx * 0.7))
                        else:
                            left_cur = max(0.0, min(float(w - 1), left_cur + left_dx * 0.7))

            if right_cur is not None:
                x_low = max(0, int(right_cur - margin))
                x_high = min(w, int(right_cur + margin))
                if split_x is not None:
                    x_low = max(x_low, split_x)
                if x_high > x_low:
                    patch = binary_roi[y_low:y_high, x_low:x_high]
                    debug_boxes.append((x_low, y_low + y_top, x_high, y_high + y_top, "R"))
                    pred_x = right_cur + right_dx
                    max_jump = 85.0 if not right_pts else 60.0
                    picked = self._pick_window_cluster(
                        patch, x_low, y_low, y_top, pred_x, min_pix, max_jump
                    )
                    if picked is not None:
                        mean_x, mean_y, pix = picked
                        step = max(-margin * 0.85, min(margin * 0.85, mean_x - right_cur))
                        right_dx = 0.6 * step + 0.4 * right_dx
                        right_cur = mean_x
                        right_pts.append((mean_x, mean_y))
                        right_pix += pix
                        right_gap = 0
                    else:
                        if right_pts:
                            right_gap += 1
                            if right_gap > max_gap:
                                right_cur = None
                            else:
                                right_cur = max(0.0, min(float(w - 1), right_cur + right_dx * 0.7))
                        else:
                            right_cur = max(0.0, min(float(w - 1), right_cur + right_dx * 0.7))

        return left_pts, right_pts, left_pix, right_pix, debug_boxes

    def _fit_lane_curve(self, pts, sub_h, total_pix):
        """Fit a 2nd-order polynomial x = a*y^2 + b*y + c with outlier pruning."""
        if len(pts) < 2:
            return None

        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)

        def _fit_once(y_arr, x_arr):
            span = float(np.max(y_arr) - np.min(y_arr))
            if y_arr.size >= 4 and span >= sub_h * 0.35:
                a_c, b_c, c_c = np.polyfit(y_arr, x_arr, 2)
                if abs(a_c) > 0.008:
                    b_c, c_c = np.polyfit(y_arr, x_arr, 1)
                    a_c = 0.0
                return float(a_c), float(b_c), float(c_c)
            b_c, c_c = np.polyfit(y_arr, x_arr, 1)
            return 0.0, float(b_c), float(c_c)

        # Iterative outlier pruning: drop single hijacked window points (>22px residual)
        for _ in range(2):
            if xs.size < 4:
                break
            a_t, b_t, c_t = _fit_once(ys, xs)
            preds = a_t * (ys ** 2) + b_t * ys + c_t
            res = np.abs(xs - preds)
            worst_idx = int(np.argmax(res))
            if float(res[worst_idx]) > 22.0:
                xs = np.delete(xs, worst_idx)
                ys = np.delete(ys, worst_idx)
            else:
                break

        y_min = float(np.min(ys))
        y_max = float(np.max(ys))
        y_span = y_max - y_min
        dx_span = float(np.max(xs) - np.min(xs))

        if y_span < max(14.0, sub_h * 0.12):
            return None
        # Reject disconnected endpoints separated by a large empty chasm
        if xs.size == 2 and y_span > 70.0:
            return None

        a, b, c = _fit_once(ys, xs)

        return {
            "coeffs": (float(a), float(b), float(c)),
            "y_min": y_min,
            "y_max": y_max,
            "y_span": y_span,
            "dx_span": dx_span,
            "n_win": int(xs.size),
            "pix": total_pix,
        }

    def _smooth_curve_fit(self, new_fit, prev_fit, miss_count, y_eval, high_conf=False):
        """Temporally smooth polynomial coefficients and hold through brief shake dropouts."""
        if new_fit is not None:
            if prev_fit is not None:
                new_x = self._eval_poly(new_fit["coeffs"], y_eval)
                prev_x = self._eval_poly(prev_fit["coeffs"], y_eval)
                # Damp sudden 1-frame jumps during single-line vibration, but snap
                # promptly when a high-confidence dual-lane lock is re-acquired on U-turn exit
                if high_conf:
                    alpha = 0.75
                elif miss_count == 0 and abs(new_x - prev_x) > 85.0:
                    alpha = 0.25
                else:
                    alpha = 0.65
                na, nb, nc = new_fit["coeffs"]
                pa, pb, pc = prev_fit["coeffs"]
                blended = {
                    "coeffs": (
                        alpha * na + (1.0 - alpha) * pa,
                        alpha * nb + (1.0 - alpha) * pb,
                        alpha * nc + (1.0 - alpha) * pc,
                    ),
                    "y_min": alpha * new_fit["y_min"] + (1.0 - alpha) * prev_fit["y_min"],
                    "y_max": alpha * new_fit["y_max"] + (1.0 - alpha) * prev_fit["y_max"],
                    "n_win": new_fit["n_win"],
                    "pix": new_fit["pix"],
                }
                return blended, 0
            return new_fit, 0

        miss_count += 1
        if prev_fit is not None and miss_count <= self.curve_hold_frames:
            held = dict(prev_fit)
            held["n_win"] = 0
            return held, miss_count
        return None, miss_count

    def _draw_curve(self, overlay, fit, y_top, y_bottom, color, thickness=4):
        """Render a fitted polynomial curve onto the overlay image."""
        h, w = overlay.shape[:2]
        y_start = max(y_top, int(fit["y_min"]) - 8)
        y_end = min(y_bottom, h - 1)
        if y_end <= y_start:
            return
        plot_y = np.linspace(y_start, y_end, 24)
        plot_x = self._eval_poly(fit["coeffs"], plot_y)
        pts = np.stack(
            [np.clip(plot_x, 0, w - 1), np.clip(plot_y, 0, h - 1)], axis=1
        ).astype(np.int32)
        cv2.polylines(overlay, [pts], isClosed=False, color=color, thickness=thickness)

    def process_frame(self, frame):
        start_time = time.time()
        params = self.get_params()

        h, w = frame.shape[:2]
        mid_x = w / 2.0

        y_top = int(h * params["roi_top_ratio"])
        y_bottom = min(h, int(h * params["roi_bottom_ratio"]))
        if y_bottom <= y_top + 20:
            y_bottom = h
            y_top = max(0, y_bottom - 40)
        y_bottom_draw = min(h - 1, y_bottom)
        y_eval = int(y_top + 0.65 * (y_bottom - y_top))
        y_look = int(y_top + 0.38 * (y_bottom - y_top))
        y_mid = int(y_top + 0.30 * (y_bottom - y_top))

        # Hexagonal ROI: narrow top for far lane, vertical lower sides down to bottom edge
        roi_pts = np.array(
            [
                [int(w * 0.02), y_bottom_draw],
                [int(w * 0.02), y_mid],
                [int(w * 0.20), y_top],
                [int(w * 0.80), y_top],
                [int(w * 0.98), y_mid],
                [int(w * 0.98), y_bottom_draw],
            ],
            dtype=np.int32,
        )

        # Process only the vertical ROI band for higher FPS on Raspberry Pi
        sub_frame = frame[y_top:y_bottom, :]
        sub_h = y_bottom - y_top
        sub_roi_pts = roi_pts.copy()
        sub_roi_pts[:, 1] -= y_top

        sub_roi_mask = np.zeros((sub_h, w), dtype=np.uint8)
        cv2.fillPoly(sub_roi_mask, [sub_roi_pts], 255)

        sub_white_mask = self._build_white_mask(sub_frame, params)
        sub_white_roi = cv2.bitwise_and(sub_white_mask, sub_roi_mask)
        above_band = frame[max(0, y_top - 25) : y_top, :]
        sub_white_roi = self._filter_tape_components(sub_white_roi, sub_frame, above_band)

        # Sliding-window curve tracking directly on the cleaned white-tape mask
        left_base, right_base = self._find_lane_bases(sub_white_roi)
        left_pts, right_pts, left_pix, right_pix, debug_boxes = (
            self._track_sliding_windows(sub_white_roi, left_base, right_base, y_top)
        )

        left_fit = self._fit_lane_curve(left_pts, sub_h, left_pix)
        right_fit = self._fit_lane_curve(right_pts, sub_h, right_pix)

        # Single-line orientation guard: only reclassify when a single lane near/past
        # center tilts very strongly toward the opposite edge (outer boundary of a sharp
        # curve that crossed mid_x). Never flip a lane whose bottom is still on its own edge.
        if left_fit is None and right_fit is not None:
            x_bot = self._eval_poly(right_fit["coeffs"], right_fit["y_max"])
            dx_up = self._eval_poly(right_fit["coeffs"], right_fit["y_min"]) - x_bot
            if x_bot < w * 0.65 and dx_up > 75.0:
                left_fit = right_fit
                right_fit = None
                self.last_right_base = None
                self.smooth_right_fit = None
        elif right_fit is None and left_fit is not None:
            x_bot = self._eval_poly(left_fit["coeffs"], left_fit["y_max"])
            dx_up = self._eval_poly(left_fit["coeffs"], left_fit["y_min"]) - x_bot
            if x_bot > w * 0.35 and dx_up < -75.0:
                right_fit = left_fit
                left_fit = None
                self.last_left_base = None
                self.smooth_left_fit = None

        # Check if we have a high-confidence dual-lane lock (valid width & genuinely
        # vertical/steep spans, not two short stubs on a horizontal U-turn wall)
        dual_high_conf = False
        if left_fit is not None and right_fit is not None:
            raw_w = self._eval_poly(right_fit["coeffs"], y_eval) - self._eval_poly(
                left_fit["coeffs"], y_eval
            )
            default_w = float(params["default_lane_width"])
            l_steep = (
                left_fit["y_span"] >= sub_h * 0.25
                and (left_fit["dx_span"] / max(1.0, left_fit["y_span"])) < 1.8
            )
            r_steep = (
                right_fit["y_span"] >= sub_h * 0.25
                and (right_fit["dx_span"] / max(1.0, right_fit["y_span"])) < 1.8
            )
            if (
                l_steep
                and r_steep
                and max(100.0, default_w * 0.72) <= raw_w <= min(w * 0.92, default_w * 1.28)
            ):
                dual_high_conf = True

        # Temporal curve smoothing + brief shake-dropout hold
        left_fit, self.left_miss_frames = self._smooth_curve_fit(
            left_fit, self.smooth_left_fit, self.left_miss_frames, y_eval, high_conf=dual_high_conf
        )
        right_fit, self.right_miss_frames = self._smooth_curve_fit(
            right_fit, self.smooth_right_fit, self.right_miss_frames, y_eval, high_conf=dual_high_conf
        )

        # Guard against swapped or overlapping curves
        if left_fit and right_fit:
            lx_eval = self._eval_poly(left_fit["coeffs"], y_eval)
            rx_eval = self._eval_poly(right_fit["coeffs"], y_eval)
            if rx_eval <= lx_eval + 55:
                if left_fit["pix"] >= right_fit["pix"]:
                    right_fit = None
                else:
                    left_fit = None

        self.smooth_left_fit = left_fit
        self.smooth_right_fit = right_fit

        overlay = frame.copy()
        if params["show_mask"]:
            mask_tint = np.zeros_like(sub_frame)
            mask_tint[:, :, 1] = sub_white_roi  # Highlight detected white pixels in green
            overlay[y_top:y_bottom, :] = cv2.addWeighted(
                sub_frame, 0.72, mask_tint, 0.65, 0
            )
            for bx1, by1, bx2, by2, side in debug_boxes:
                box_color = (255, 160, 60) if side == "L" else (80, 220, 120)
                cv2.rectangle(overlay, (bx1, by1), (bx2, by2), box_color, 1)

        cv2.polylines(overlay, [roi_pts], isClosed=True, color=(255, 255, 0), thickness=2)

        curve_tag = ""
        if left_fit and right_fit:
            lane_mode = "both"
            self.lost_frames = 0
            self.last_left_base = self._eval_poly(left_fit["coeffs"], y_bottom)
            self.last_right_base = self._eval_poly(right_fit["coeffs"], y_bottom)

            lx_near = self._eval_poly(left_fit["coeffs"], y_eval)
            rx_near = self._eval_poly(right_fit["coeffs"], y_eval)
            measured_width = rx_near - lx_near
            default_w = float(params["default_lane_width"])
            min_w = max(100.0, default_w * 0.78)
            max_w = min(w * 0.92, default_w * 1.22)
            if min_w <= measured_width <= max_w:
                self.estimated_lane_width = (
                    0.92 * self.estimated_lane_width + 0.08 * measured_width
                )

            y_look_eff = max(y_look, int(max(left_fit["y_min"], right_fit["y_min"])))
            lx_far = self._eval_poly(left_fit["coeffs"], y_look_eff)
            rx_far = self._eval_poly(right_fit["coeffs"], y_look_eff)

            center_near = (lx_near + rx_near) * 0.5
            center_far = (lx_far + rx_far) * 0.5
            # Blend near + lookahead center for smoother curve entry
            lane_center = 0.70 * center_near + 0.30 * center_far

            curve_shift = center_far - center_near
            if curve_shift < -18:
                curve_tag = " [Curve L]"
            elif curve_shift > 18:
                curve_tag = " [Curve R]"

            self._draw_curve(overlay, left_fit, y_top, y_bottom, (255, 120, 0), 4)
            self._draw_curve(overlay, right_fit, y_top, y_bottom, (0, 255, 0), 4)

            # Draw curved centerline trajectory
            y_c_start = max(y_top, int(max(left_fit["y_min"], right_fit["y_min"])))
            if y_bottom > y_c_start:
                cy = np.linspace(y_c_start, y_bottom, 20)
                cx = 0.5 * (
                    self._eval_poly(left_fit["coeffs"], cy)
                    + self._eval_poly(right_fit["coeffs"], cy)
                )
                c_pts = np.stack(
                    [np.clip(cx, 0, w - 1), np.clip(cy, 0, h - 1)], axis=1
                ).astype(np.int32)
                cv2.polylines(overlay, [c_pts], isClosed=False, color=(0, 255, 255), thickness=2)

        elif left_fit:
            lane_mode = "left_only"
            self.lost_frames = 0
            self.last_left_base = self._eval_poly(left_fit["coeffs"], y_bottom)
            if self.right_miss_frames > self.curve_hold_frames:
                self.last_right_base = None
            y_look_eff = max(y_look, int(left_fit["y_min"]))
            lx_near = self._eval_poly(left_fit["coeffs"], y_eval)
            lx_far = self._eval_poly(left_fit["coeffs"], y_look_eff)
            # Taper estimated half-width slightly at higher y due to perspective
            half_w_near = self.estimated_lane_width * 0.5
            half_w_far = half_w_near * 0.80
            # Shift more weight to lookahead when the outer tape bends sharply
            bend = abs(lx_far - lx_near)
            w_far = min(0.50, 0.30 + max(0.0, bend - 30.0) * 0.004)
            lane_center = (1.0 - w_far) * (lx_near + half_w_near) + w_far * (lx_far + half_w_far)
            if lx_far - lx_near > 22:
                curve_tag = " [Curve R]"
            elif lx_far - lx_near < -22:
                curve_tag = " [Curve L]"
            self._draw_curve(overlay, left_fit, y_top, y_bottom, (255, 120, 0), 4)

        elif right_fit:
            lane_mode = "right_only"
            self.lost_frames = 0
            self.last_right_base = self._eval_poly(right_fit["coeffs"], y_bottom)
            if self.left_miss_frames > self.curve_hold_frames:
                self.last_left_base = None
            y_look_eff = max(y_look, int(right_fit["y_min"]))
            rx_near = self._eval_poly(right_fit["coeffs"], y_eval)
            rx_far = self._eval_poly(right_fit["coeffs"], y_look_eff)
            half_w_near = self.estimated_lane_width * 0.5
            half_w_far = half_w_near * 0.80
            bend = abs(rx_far - rx_near)
            w_far = min(0.50, 0.30 + max(0.0, bend - 30.0) * 0.004)
            lane_center = (1.0 - w_far) * (rx_near - half_w_near) + w_far * (rx_far - half_w_far)
            if rx_far - rx_near < -22:
                curve_tag = " [Curve L]"
            elif rx_far - rx_near > 22:
                curve_tag = " [Curve R]"
            self._draw_curve(overlay, right_fit, y_top, y_bottom, (0, 255, 0), 4)

        else:
            lane_mode = "lost"
            self.lost_frames += 1
            if self.lost_frames > 15:
                self.last_left_base = None
                self.last_right_base = None
                self.offset_history.clear()
            # Gently decay toward 0 if lost for many frames
            if self.lost_frames <= 12:
                lane_center = mid_x + self.smoothed_offset
            else:
                lane_center = mid_x + self.smoothed_offset * 0.85

        raw_offset = float(lane_center - mid_x)
        if lane_mode != "lost" and abs(raw_offset) >= 18.0:
            self.last_turn_dir = 1 if raw_offset > 0 else -1
        # 3-frame median filter rejects single-frame vibration spikes
        if lane_mode != "lost":
            self.offset_history.append(raw_offset)
            filtered_offset = float(np.median(self.offset_history))
        else:
            filtered_offset = raw_offset

        # Asymmetric slew-rate + EMA: damp outward spikes from shake, but return
        # rapidly toward 0 when exiting a curve so steering stops before overshooting
        returning_to_center = abs(filtered_offset) < abs(self.smoothed_offset)
        max_delta = 60.0 if returning_to_center else 35.0
        ema_alpha = 0.85 if returning_to_center else 0.60

        delta = max(-max_delta, min(max_delta, filtered_offset - self.smoothed_offset))
        clamped_offset = self.smoothed_offset + delta
        self.smoothed_offset = ema_alpha * clamped_offset + (1.0 - ema_alpha) * self.smoothed_offset
        offset = self.smoothed_offset
        self.last_offset = offset

        # Draw target lane center and frame center markers
        target_x = int(max(0, min(w - 1, round(mid_x + offset))))
        cv2.line(overlay, (int(mid_x), y_eval - 14), (int(mid_x), y_eval + 14), (200, 200, 200), 2)
        cv2.circle(overlay, (target_x, y_eval), 7, (0, 0, 255), -1)
        cv2.line(overlay, (int(mid_x), y_eval), (target_x, y_eval), (0, 0, 255), 2)

        now = time.time()
        dt = now - self.prev_time
        fps = 1.0 / dt if dt > 0 else 0.0
        self.prev_time = now
        latency_ms = (now - start_time) * 1000.0

        active_windows = (left_fit["n_win"] if left_fit else 0) + (
            right_fit["n_win"] if right_fit else 0
        )
        self.last_status = {
            "lane_mode": lane_mode,
            "lane_detected": lane_mode != "lost",
            "lane_width": round(self.estimated_lane_width, 1),
            "fps": round(fps, 1),
            "latency_ms": round(latency_ms, 1),
            "filtered_lines": active_windows,
        }

        mode_color = {
            "both": (0, 255, 0),
            "left_only": (0, 215, 255),
            "right_only": (0, 215, 255),
            "lost": (0, 0, 255),
        }[lane_mode]

        cv2.putText(
            overlay,
            f"Lane: {lane_mode}{curve_tag} | Offset: {offset:+.1f}px",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            mode_color,
            2,
        )
        cv2.putText(
            overlay,
            f"FPS: {fps:.1f} | Latency: {latency_ms:.1f}ms | Width: {int(self.estimated_lane_width)}px",
            (15, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 180, 255),
            2,
        )

        return overlay, offset
