"""
荔枝计数系统 - UI 绘制模块
"""

from pathlib import Path
import numpy as np
import cv2


def draw_thumbnails(canvas, ir1_image, depth_image,
                    thumb_w=200, thumb_h=120):
    h, w = canvas.shape[:2]

    try:
        ir_small = cv2.resize(ir1_image, (thumb_w, thumb_h))
        ir_bgr   = cv2.cvtColor(ir_small, cv2.COLOR_GRAY2BGR)

        x0 = w - thumb_w - 10
        y0 = h - thumb_h - 10
        canvas[y0:y0 + thumb_h, x0:x0 + thumb_w] = ir_bgr
        cv2.rectangle(canvas,
                      (x0, y0), (x0 + thumb_w, y0 + thumb_h),
                      (0, 255, 0), 1)
        cv2.putText(canvas, "IR-L",
                    (x0 + 4, y0 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    except:
        pass

    try:
        dep_norm  = cv2.convertScaleAbs(depth_image, alpha=0.04)
        dep_color = cv2.applyColorMap(dep_norm, cv2.COLORMAP_JET)
        dep_small = cv2.resize(dep_color, (thumb_w, thumb_h))

        x0 = w - thumb_w * 2 - 20
        y0 = h - thumb_h - 10
        canvas[y0:y0 + thumb_h, x0:x0 + thumb_w] = dep_small
        cv2.rectangle(canvas,
                      (x0, y0), (x0 + thumb_w, y0 + thumb_h),
                      (0, 200, 255), 1)
        cv2.putText(canvas, "Depth",
                    (x0 + 4, y0 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
    except:
        pass


def draw_ui(display, state, frame_count, gyro_count, accel_count,
            elapsed, preset_name, dup_count, lead_remain,
            rgb_status, ir1_image, depth_image,
            extract_status=None, h5_info=None, output_dir=None):
    h, w = display.shape[:2]

    if state == 'lead':
        cv2.rectangle(display, (0, 0), (w, 55), (0, 100, 200), -1)
        cv2.putText(display,
                    f"IMU pre-recording... {lead_remain:.1f}s",
                    (20, 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)

    elif state == 'recording':
        cv2.rectangle(display, (0, 0), (w, 110), (40, 40, 40), -1)
        cv2.circle(display, (30, 35), 12, (0, 0, 255), -1)
        cv2.putText(display, f"REC {elapsed:.1f}s",
                    (55, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)
        cv2.putText(display,
                    f"Saved:{frame_count}  "
                    f"Gyro:{gyro_count}  Accel:{accel_count}  "
                    f"dup_skip:{dup_count}",
                    (250, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1)
        if elapsed > 0:
            cv2.putText(display,
                        f"img={frame_count / elapsed:.1f}Hz  "
                        f"gyro={gyro_count / elapsed:.0f}Hz  "
                        f"accel={accel_count / elapsed:.0f}Hz",
                        (250, 58), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 255, 0), 1)
        cv2.putText(display, f"Preset: {preset_name}",
                    (w - 280, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (180, 180, 180), 1)

    else:
        cv2.rectangle(display, (0, 0), (w, 55), (40, 40, 40), -1)
        cv2.putText(display, "[r]Record  [q]Quit",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
        cv2.putText(display, f"Preset: {preset_name}",
                    (w - 280, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (180, 180, 180), 1)
        if output_dir:
            dir_name = Path(output_dir).name
            cv2.putText(display, f"Dir: {dir_name}",
                        (20, 52), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 200, 200), 1)
        if extract_status:
            cv2.putText(display, extract_status,
                        (20, 68), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 220, 220), 1)
        elif h5_info:
            cv2.putText(display, h5_info,
                        (20, 68), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 220, 220), 1)

    if rgb_status:
        auto_str  = "AE:ON" if rgb_status.get('auto') else "AE:OFF"
        exp_val   = rgb_status.get('exposure')
        gain_val  = rgb_status.get('gain')
        contrast_val = rgb_status.get('contrast')
        bright_val   = rgb_status.get('brightness')
        sat_val      = rgb_status.get('saturation')
        auto_wb      = rgb_status.get('auto_wb', True)
        wb_temp      = rgb_status.get('wb_temp', 5200)
        exp_str   = f"Exp:{exp_val:.0f}us" if exp_val is not None else "Exp:--"
        gain_str  = f"G:{gain_val:.0f}" if gain_val is not None else "G:--"
        con_str   = f"C:{contrast_val:.0f}" if contrast_val is not None else "C:--"
        bri_str   = f"B:{bright_val:.0f}" if bright_val is not None else "B:--"
        sat_str   = f"S:{sat_val:.0f}" if sat_val is not None else "S:--"
        wb_str    = "AWB" if auto_wb else f"WB:{wb_temp:.0f}K"
        info_str  = f"{auto_str}  {exp_str}  {gain_str}  {bri_str}  {con_str}  {sat_str}  {wb_str}"

        cv2.rectangle(display, (0, h - 48), (w, h), (30, 30, 30), -1)
        cv2.putText(display, info_str,
                    (10, h - 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 220, 220), 1)
        hint = "[+/-]Exp  [z/x]Gain  [c/v]Bright  [[]/]]Contrast  [b/n]Sat  [w]WB  [s/d]ColorTemp"
        cv2.putText(display, hint,
                    (10, h - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (150, 150, 150), 1)

    draw_thumbnails(display, ir1_image, depth_image)