"""
荔枝计数系统 - ZED2 录制器 v1.2
HDF5录制后自动提取并清理（删除 recording.h5）

按键说明：
  [r]       开始/停止录制
  [q/ESC]   退出
  [+/=]     增加曝光         [-]  减少曝光
  [z]       增加增益         [x]  减少增益
  [c]       减少亮度         [v]  增加亮度
  [[]       减少对比度       []]  增加对比度
  [b]       减少饱和度       [n]  增加饱和度
  [m]       减少锐度         [,]  增加锐度
  [a]       切换自动/手动曝光
  [w]       切换自动/手动白平衡
  [s]       降低色温(200K)   [d]  升高色温(200K)
"""

import pyzed.sl as sl
import numpy as np
import cv2
import sys
import time
import json
import shutil
import threading
import ctypes
from pathlib import Path


def _set_highres_timer():
    try:
        winmm = ctypes.WinDLL('winmm')
        winmm.timeBeginPeriod(1)
    except Exception:
        pass


_set_highres_timer()

from .config import CONFIG, PRESETS
from .utils import P, get_next_output_dir, create_output_dirs
from .camera import ZEDCameraController
from .imu import ZEDIMUCollector, finish_recording
from .device import get_device_info, generate_yaml
from .ui import draw_ui
from .hdf5 import HDF5Writer, extract_and_cleanup


class FrameSyncManager:
    def __init__(self):
        self.last_ts = -1
        self.dup_count = 0

    def should_save(self, timestamp_ns):
        if timestamp_ns <= self.last_ts:
            self.dup_count += 1
            return False
        self.last_ts = timestamp_ns
        return True


def main():
    preset_key = CONFIG['PRESET']
    preset_config = PRESETS[preset_key]
    output_dir = get_next_output_dir(CONFIG['OUTPUT_BASE'], preset_key)

    P("=" * 70)
    P("  ZED2 Recorder v1.2 (HDF5 sync write)")
    P("=" * 70)
    P(f"  Preset: {preset_key} - {preset_config['name']}")
    P(f"  Output: {output_dir}")
    rgb_cfg = CONFIG['RGB']
    exp_info = 'auto' if rgb_cfg['auto_exposure'] else f"manual {rgb_cfg['exposure']}"
    P(f"  Exposure: {exp_info}  Gain: {rgb_cfg['gain']}")
    P("=" * 70)

    P("\n[1/5] Init ZED2...")
    zed = sl.Camera()

    init_params = sl.InitParameters()
    init_params.camera_resolution = getattr(sl.RESOLUTION, preset_config['resolution'])
    init_params.camera_fps = preset_config['fps']
    init_params.depth_mode = getattr(sl.DEPTH_MODE, preset_config['depth_mode'])
    init_params.coordinate_units = sl.UNIT.MILLIMETER
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    init_params.depth_stabilization = 0
    init_params.sensors_required = True

    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        P(f"  [X] Open failed: {status}")
        return

    cam_info = zed.get_camera_information()
    P(f"  ZED2 SN:{cam_info.serial_number}")

    P("\n[2/5] Init IMU...")
    imu_collector = ZEDIMUCollector()
    P("  OK")

    P("\n[3/5] Camera settings...")
    rgb_ctrl = ZEDCameraController(zed, CONFIG['RGB'])
    rgb_ctrl.apply_all()

    P("\n[4/5] Prepare dirs...")
    dirs = create_output_dirs(output_dir)
    P("  OK")

    runtime_params = sl.RuntimeParameters()

    w = preset_config['width']
    h = preset_config['height']

    P("  Warmup 30 frames...", end='')
    sensors_data = sl.SensorsData()
    rgb_mat = sl.Mat()
    depth_mat = sl.Mat()
    gray_left_mat = sl.Mat()
    gray_right_mat = sl.Mat()

    color_bgr = np.empty((h, w, 3), dtype=np.uint8)
    depth_float = np.empty((h, w), dtype=np.float32)
    depth_mm = np.empty((h, w), dtype=np.uint16)

    for _ in range(30):
        zed.grab(runtime_params)
        zed.get_sensors_data(sensors_data, sl.TIME_REFERENCE.CURRENT)
        imu_collector.feed(sensors_data.get_imu_data())
    P(" OK")

    P("\n[5/5] Ready")
    P("  [r]Record  [q]Quit")
    P("  [+/-]Exp  [z/x]Gain  [c/v]Bright  [[]/]]Contrast")
    P("  [b/n]Sat  [m/,]Sharp  [a]AE  [w]WB  [s/d]ColorTemp")
    P("=" * 70)

    window_name = f"ZED2 v1.2 - {preset_key}"
    if CONFIG['SHOW_PREVIEW']:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

    state = 'idle'
    frame_count = 0
    start_time = None
    imu_saved = 0
    sync_mgr = FrameSyncManager()
    cam_status = rgb_ctrl.get_status()
    hdf5_writer = None
    last_h5_path = None
    svo_path = None

    extract_lock = threading.Lock()
    extract_state = {
        "running": False, "done": False, "error": None,
        "cur": 0, "total": 0,
    }

    def _start_background_extract(h5_path: Path):
        def _progress(cur, total):
            with extract_lock:
                extract_state["cur"] = int(cur)
                extract_state["total"] = int(total)

        def _worker():
            with extract_lock:
                extract_state["running"] = True
                extract_state["done"] = False
                extract_state["error"] = None
                extract_state["cur"] = 0
                extract_state["total"] = 0
            try:
                extract_and_cleanup(h5_path, output_dir, progress_cb=_progress)
            except Exception as e:
                with extract_lock:
                    extract_state["error"] = str(e)
            finally:
                with extract_lock:
                    extract_state["running"] = False
                    extract_state["done"] = True

        threading.Thread(target=_worker, daemon=True).start()

    def _get_extract_status():
        with extract_lock:
            if extract_state["running"]:
                cur, total = extract_state["cur"], extract_state["total"]
                if total > 0:
                    return f"Extract: {cur}/{total} ({100*cur/total:.0f}%)"
                return "Extracting..."
            if extract_state["done"] and extract_state["error"]:
                return f"Extract failed: {extract_state['error']}"
            if extract_state["done"]:
                return "Extract done"
        return None

    def _extract_imu_from_svo(svo_path: Path):
        """从 SVO 文件回放提取完整 IMU 数据（回放时每帧仍只有 1 个样本，
        若需全 400Hz IMU 请用 ZED_SVO_Editor CLI 工具导出）"""
        if not svo_path.exists():
            return
        P("  Extract IMU from SVO...")
        try:
            import pyzed.sl as sl
            playback_init = sl.InitParameters()
            playback_init.set_from_svo_file(str(svo_path))
            playback_init.sensors_required = True
            playback_zed = sl.Camera()
            if playback_zed.open(playback_init) != sl.ERROR_CODE.SUCCESS:
                P("  [!] SVO playback open failed")
                return
            runtime = sl.RuntimeParameters()
            playback_imu = []
            while playback_zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
                sd = sl.SensorsData()
                playback_zed.get_sensors_data(sd, sl.TIME_REFERENCE.CURRENT)
                imu = sd.get_imu_data()
                ts = imu.timestamp.get_nanoseconds()
                acc = imu.get_linear_acceleration()
                ang = imu.get_angular_velocity()
                playback_imu.append((ts, ang[0], ang[1], ang[2], acc[0], acc[1], acc[2]))
            playback_zed.close()
            if playback_imu:
                csv_path = dirs['imu0'] / 'data_svo.csv'
                with open(csv_path, 'w') as f:
                    f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],"
                            "w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
                    for row in playback_imu:
                        f.write(f"{row[0]},{row[1]:.10f},{row[2]:.10f},{row[3]:.10f},"
                                f"{row[4]:.10f},{row[5]:.10f},{row[6]:.10f}\n")
                P(f"  OK IMU from SVO: {len(playback_imu)} entries -> {csv_path.name}")
        except Exception as e:
            P(f"  [!] SVO IMU extract failed: {e}")

    def stop_recording(reason="manual stop"):
        nonlocal state, hdf5_writer, last_h5_path, imu_saved, frame_count, start_time, svo_path

        state = "idle"
        imu_collector.stop_recording()

        try:
            zed.disable_recording()
        except:
            pass

        if hdf5_writer:
            last_h5_path = hdf5_writer.close()
            hdf5_writer = None

        imu_saved = finish_recording(dirs, imu_collector)

        et = time.time() - start_time if start_time else 0
        P(f"\n  [STOP] {reason}")
        P(f"  img={frame_count} imu={imu_saved} time={et:.1f}s")

        if last_h5_path and Path(last_h5_path).exists():
            P("  Background extract HDF5...")
            _start_background_extract(Path(last_h5_path))

        if svo_path and svo_path.exists():
            threading.Thread(target=_extract_imu_from_svo, args=(svo_path,), daemon=True).start()

    last_grab_time = time.monotonic()
    last_status_time = time.monotonic()
    grab_watchdog_timeout = 5.0
    reinit_attempts = 0
    max_reinit_attempts = 3

    def _reinit_camera():
        nonlocal reinit_attempts
        reinit_attempts += 1
        if reinit_attempts > max_reinit_attempts:
            P(f"\n  [X] Camera reinit failed after {max_reinit_attempts} attempts, exit.")
            return False
        P(f"\n  [!] Reinit camera (attempt {reinit_attempts}/{max_reinit_attempts})...")
        try:
            zed.close()
        except:
            pass
        time.sleep(0.5)
        status = zed.open(init_params)
        if status != sl.ERROR_CODE.SUCCESS:
            P(f"  [X] Reopen failed: {status}")
            return False
        rgb_ctrl.apply_all()
        reinit_attempts = 0
        P("  OK")
        return True

    def _generate_configs():
        nonlocal frame_count, imu_saved, start_time
        if frame_count == 0:
            out_dir = Path(output_dir)
            if out_dir.exists():
                P(f"\n  No recording, cleanup: {out_dir}")
                try:
                    shutil.rmtree(out_dir)
                except Exception as e:
                    P(f"  [!] Cleanup failed: {e}")
            return
        P("\n" + "=" * 70)
        P("  Generating config files...")
        device_info = get_device_info(zed, preset_config)
        generate_yaml(output_dir, device_info, preset_config, preset_key)
        device_info['rgb_settings'] = rgb_ctrl.get_status()

        def _clean_json(obj):
            if isinstance(obj, dict):
                return {k: _clean_json(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_clean_json(v) for v in obj]
            if isinstance(obj, (int, float, str, bool, type(None))):
                return obj
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return _clean_json(obj.tolist())
            if hasattr(obj, 'name'):
                return str(obj.name)
            return str(obj)

        json_path = Path(output_dir) / 'camera_info.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(_clean_json(device_info), f, indent=2, ensure_ascii=False)
        P(f"  OK camera_info.json")
        P(f"     Left: fx={device_info['left']['fx']:.2f} "
          f"fy={device_info['left']['fy']:.2f} "
          f"cx={device_info['left']['cx']:.2f} "
          f"cy={device_info['left']['cy']:.2f}")
        et = time.time() - start_time if start_time else 0
        P(f"\n  Final: img={frame_count} imu={imu_saved} {et:.1f}s")
        P(f"  Output: {output_dir}")
        P("=" * 70)

    try:
        while True:
            now = time.monotonic()

            err = zed.grab(runtime_params)

            if err == sl.ERROR_CODE.CAMERA_REBOOTING:
                P("  [!] Camera rebooting, waiting...")
                time.sleep(0.5)
                continue

            if err != sl.ERROR_CODE.SUCCESS:
                idle_since = now - last_grab_time
                if idle_since > grab_watchdog_timeout:
                    P(f"  [!] No frame for {idle_since:.0f}s, watchdog triggers reinit")
                    if not _reinit_camera():
                        break
                    last_grab_time = time.monotonic()
                else:
                    time.sleep(0.001)
                continue

            last_grab_time = now
            reinit_attempts = 0

            IMU_INTERVAL = 0.0025
            IMU_POLL_MAX = 0.035

            zed.get_sensors_data(sensors_data, sl.TIME_REFERENCE.CURRENT)
            imu_collector.feed(sensors_data.get_imu_data())

            poll_start = time.perf_counter()
            next_poll = poll_start + IMU_INTERVAL
            poll_end = poll_start + IMU_POLL_MAX
            while time.perf_counter() < poll_end:
                if time.perf_counter() >= next_poll:
                    zed.get_sensors_data(sensors_data, sl.TIME_REFERENCE.CURRENT)
                    imu_collector.feed(sensors_data.get_imu_data())
                    next_poll += IMU_INTERVAL
                time.sleep(0.001)

            if zed.retrieve_image(rgb_mat, sl.VIEW.LEFT) != sl.ERROR_CODE.SUCCESS:
                continue

            ts_ns = rgb_mat.timestamp.get_nanoseconds()
            should_save = sync_mgr.should_save(ts_ns)
            need_save = (state == 'recording') and should_save

            rgba_data = rgb_mat.get_data()
            if rgba_data is None:
                continue
            if rgba_data.ndim == 3 and rgba_data.shape[2] == 4:
                cv2.cvtColor(rgba_data, cv2.COLOR_BGRA2BGR, dst=color_bgr)
            elif rgba_data.ndim == 3 and rgba_data.shape[2] == 3:
                cv2.cvtColor(rgba_data, cv2.COLOR_RGB2BGR, dst=color_bgr)
            else:
                continue

            zed.retrieve_image(gray_left_mat, sl.VIEW.LEFT_GRAY)
            zed.retrieve_image(gray_right_mat, sl.VIEW.RIGHT_GRAY)
            gray_data = gray_left_mat.get_data()
            gray_right_data = gray_right_mat.get_data()

            if need_save:
                if zed.retrieve_measure(depth_mat, sl.MEASURE.DEPTH) != sl.ERROR_CODE.SUCCESS:
                    continue
                depth_raw = depth_mat.get_data()
                if depth_raw is None:
                    continue
                np.copyto(depth_float, depth_raw)
                np.nan_to_num(depth_float, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                np.clip(depth_float, 0, 65535, out=depth_float)
                depth_mm[:] = depth_float.astype(np.uint16)

            if state == 'lead':
                elapsed_lead = time.time() - start_time
                if elapsed_lead >= 1.0:
                    state = 'recording'
                    gc, ac = imu_collector.get_counts()
                    max_frames = int(CONFIG['DURATION'] * preset_config['fps'] * 1.5)
                    hdf5_writer = HDF5Writer(output_dir, preset_config, max_frames)

                    svo_path = Path(output_dir) / "recording.svo"
                    try:
                        rec_params = sl.RecordingParameters(str(svo_path), sl.SVO_COMPRESSION_MODE.H264)
                        zed.enable_recording(rec_params)
                        P(f"  SVO recording: {svo_path.name}")
                    except Exception as e:
                        P(f"  [!] SVO start failed: {e}")
                        svo_path = None

                    P(f"  Recording started (imu={gc})")

            if need_save:
                ok = hdf5_writer.write_frame(
                    color_bgr, depth_mm, gray_data, gray_right_data, ts_ns)
                if ok:
                    frame_count += 1
                else:
                    P("  [!] HDF5 full")
                    stop_recording("HDF5 full")

                elapsed = time.time() - start_time
                if CONFIG['DURATION'] > 0 and elapsed >= CONFIG['DURATION'] + 1.0:
                    stop_recording("duration limit")

            if now - last_status_time >= 2.0:
                cam_status = rgb_ctrl.get_status()
                last_status_time = now

            if CONFIG['SHOW_PREVIEW']:
                display = color_bgr.copy()
                gc, ac = imu_collector.get_counts()
                imu_total = gc + ac
                elapsed = time.time() - start_time if start_time else 0
                lead_rem = max(0.0, 1.0 - elapsed) if state == 'lead' else 0.0

                if need_save:
                    draw_ui(display, state, frame_count, imu_total,
                            elapsed, preset_config['name'],
                            sync_mgr.dup_count, lead_rem,
                            cam_status, gray_data, depth_mm,
                            extract_status=_get_extract_status())
                else:
                    ph = np.zeros((h, w), dtype=np.uint16)
                    draw_ui(display, state, frame_count, imu_total,
                            elapsed, preset_config['name'],
                            sync_mgr.dup_count, lead_rem,
                            cam_status, gray_data, ph,
                            extract_status=_get_extract_status())

                display = cv2.resize(display, (640, 360))
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF

                if key == -1:
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        P("\n  Window closed, exit...")
                        break

                if key in (ord('r'), ord('R')):
                    if state == 'idle':
                        state = 'lead'
                        frame_count = 0
                        start_time = time.time()
                        sync_mgr = FrameSyncManager()
                        imu_collector.start_recording()
                        P(f"\n  REC START (IMU lead 1.0s)")
                    elif state == 'recording':
                        stop_recording("manual stop")

                elif key in (ord('q'), ord('Q'), 27):
                    if state == 'recording':
                        stop_recording("exit")
                    _generate_configs()
                    P("\n  Exit...")
                    break

                elif key in (ord('+'), ord('=')):
                    rgb_ctrl.exposure_up(); cam_status = rgb_ctrl.get_status()
                elif key == ord('-'):
                    rgb_ctrl.exposure_down(); cam_status = rgb_ctrl.get_status()
                elif key == ord('z'):
                    rgb_ctrl.gain_up(); cam_status = rgb_ctrl.get_status()
                elif key == ord('x'):
                    rgb_ctrl.gain_down(); cam_status = rgb_ctrl.get_status()
                elif key in (ord('a'), ord('A')):
                    rgb_ctrl.toggle_auto_exposure(); cam_status = rgb_ctrl.get_status()
                elif key == ord(']'):
                    rgb_ctrl.contrast_up(); cam_status = rgb_ctrl.get_status()
                elif key == ord('['):
                    rgb_ctrl.contrast_down(); cam_status = rgb_ctrl.get_status()
                elif key == ord('c'):
                    rgb_ctrl.brightness_down(); cam_status = rgb_ctrl.get_status()
                elif key == ord('v'):
                    rgb_ctrl.brightness_up(); cam_status = rgb_ctrl.get_status()
                elif key == ord('b'):
                    rgb_ctrl.saturation_down(); cam_status = rgb_ctrl.get_status()
                elif key == ord('n'):
                    rgb_ctrl.saturation_up(); cam_status = rgb_ctrl.get_status()
                elif key == ord('m'):
                    rgb_ctrl.sharpness_down(); cam_status = rgb_ctrl.get_status()
                elif key == ord(','):
                    rgb_ctrl.sharpness_up(); cam_status = rgb_ctrl.get_status()
                elif key in (ord('w'), ord('W')):
                    rgb_ctrl.toggle_auto_white_balance(); cam_status = rgb_ctrl.get_status()
                elif key == ord('s'):
                    rgb_ctrl.wb_temp_down(); cam_status = rgb_ctrl.get_status()
                elif key == ord('d'):
                    rgb_ctrl.wb_temp_up(); cam_status = rgb_ctrl.get_status()

    except KeyboardInterrupt:
        P("\n  Interrupted")
        _generate_configs()

    finally:
        if state == 'recording':
            stop_recording("finally")

        try:
            zed.close()
        except:
            pass
        if CONFIG['SHOW_PREVIEW']:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    if sys.platform == 'win32':
        try:
            import codecs
            sys.stdout = codecs.getwriter('utf-8')(
                sys.stdout.buffer, 'strict')
            sys.stderr = codecs.getwriter('utf-8')(
                sys.stderr.buffer, 'strict')
        except:
            pass
    main()
