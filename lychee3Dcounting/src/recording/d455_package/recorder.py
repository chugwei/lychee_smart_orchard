"""
荔枝计数系统 - D455 录制器 v4.2
支持 v1（自动提取）和 v2（保留 HDF5 后期提取）双模式

通过 config.py 中 AUTO_EXTRACT 切换：
  AUTO_EXTRACT=True  → v1: 录制后自动提取并删除 HDF5
  AUTO_EXTRACT=False → v2: 保留 HDF5，使用 extract 子命令后期提取

按键说明：
  [r]       开始/停止录制
  [q/ESC]   退出
  [+/=]     增加曝光         [-]  减少曝光
  [z]       增加增益         [x]  减少增益
  [c]       减少亮度         [v]  增加亮度
  [[]       减少对比度       []]  增加对比度
  [b]       减少饱和度       [n]  增加饱和度
  [a]       切换自动/手动曝光
  [w]       切换自动/手动白平衡
  [s]       降低色温(200K)   [d]  升高色温(200K)
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import sys
import time
import json
import shutil
import threading
from pathlib import Path

from .config import CONFIG, PRESETS, save_rgb_params, load_rgb_params
from .utils import P, get_next_output_dir, create_output_dirs
from .camera import RGBController
from .imu import IMUCollector, finish_recording
from .device import get_device_info, generate_yaml
from .ui import draw_ui
from .hdf5 import HDF5Writer, extract_and_cleanup


class FrameSyncManager:
    def __init__(self):
        self.last_ir_ts = -1
        self.dup_count = 0
        self.total_received = 0

    def should_save(self, ir1_frame, color_frame):
        self.total_received += 1
        ir_ts_ns = int(ir1_frame.get_timestamp() * 1e6)
        if ir_ts_ns <= self.last_ir_ts:
            self.dup_count += 1
            return False, 0
        self.last_ir_ts = ir_ts_ns
        return True, ir_ts_ns


def main():
    preset_key = CONFIG['PRESET']
    preset_config = PRESETS[preset_key]

    # 加载上次保存的RGB参数（如果有）
    saved_rgb = load_rgb_params()
    if saved_rgb:
        CONFIG['RGB'].update(saved_rgb)
        exp_info = '自动' if saved_rgb.get('auto_exposure') else f"手动 {saved_rgb.get('exposure', '?')}us"
        P(f"  ✅ 已加载上次RGB参数: 曝光={exp_info}  增益={saved_rgb.get('gain', '?')}")

    output_dir = get_next_output_dir(CONFIG['OUTPUT_BASE'], preset_key)

    P("=" * 70)
    auto_extract = CONFIG['AUTO_EXTRACT']
    mode_str = "v1:自动提取" if auto_extract else "v2:保留HDF5"
    P(f"  荔枝计数系统 - D455 录制器 v4.2 (模式: {mode_str})")
    P("=" * 70)
    P(f"  预设: {preset_key} - {preset_config['name']}")
    P(f"  输出: {output_dir}")
    rgb_cfg = CONFIG['RGB']
    exp_info = '自动' if rgb_cfg['auto_exposure'] else f"手动 {rgb_cfg['exposure']}us"
    P(f"  曝光: {exp_info}  增益: {rgb_cfg['gain']}")
    P("=" * 70)

    P("\n[1/5] 查找设备...")
    ctx = rs.context()
    dev_list = ctx.query_devices()
    if len(dev_list) == 0:
        P("  ❌ 未找到 RealSense 设备")
        return
    device = dev_list[0]
    P(f"  {device.get_info(rs.camera_info.name)}  "
      f"SN:{device.get_info(rs.camera_info.serial_number)}")

    motion_sensor = None
    for s in device.sensors:
        if s.get_info(rs.camera_info.name) == 'Motion Module':
            motion_sensor = s
    if not motion_sensor:
        P("  ❌ 未找到 IMU")
        return

    P("\n[2/5] 启动 IMU...")
    imu_collector = IMUCollector()

    imu_profiles = []
    for sp in motion_sensor.get_stream_profiles():
        if (sp.stream_type() == rs.stream.accel
                and sp.fps() == preset_config['imu']['accel_fps']):
            imu_profiles.append(sp)
        elif (sp.stream_type() == rs.stream.gyro
              and sp.fps() == preset_config['imu']['gyro_fps']):
            imu_profiles.append(sp)
    if len(imu_profiles) < 2:
        for sp in motion_sensor.get_stream_profiles():
            if sp.stream_type() in [rs.stream.accel, rs.stream.gyro]:
                if not any(p.stream_type() == sp.stream_type()
                           for p in imu_profiles):
                    imu_profiles.append(sp)

    motion_sensor.open(imu_profiles)
    motion_sensor.start(imu_collector._imu_callback)
    P("  ✅ IMU 已启动")

    t0 = time.time()
    while (imu_collector.first_gyro_ts is None
           or imu_collector.first_accel_ts is None):
        time.sleep(0.05)
        if time.time() - t0 > 5:
            break
    P("  ✅ IMU 数据就绪")

    P("\n[3/5] 启动图像 Pipeline...")
    pipeline = rs.pipeline(ctx)
    rs_config = rs.config()
    rs_config.enable_device(device.get_info(rs.camera_info.serial_number))

    rgb_c = preset_config['rgb']
    depth_c = preset_config['depth']
    ir_c = preset_config['ir']

    rs_config.enable_stream(
        rs.stream.color,
        rgb_c['width'], rgb_c['height'], rs.format.bgr8, rgb_c['fps'])
    rs_config.enable_stream(
        rs.stream.depth,
        depth_c['width'], depth_c['height'], rs.format.z16, depth_c['fps'])
    rs_config.enable_stream(
        rs.stream.infrared, 1,
        ir_c['width'], ir_c['height'], rs.format.y8, ir_c['fps'])
    rs_config.enable_stream(
        rs.stream.infrared, 2,
        ir_c['width'], ir_c['height'], rs.format.y8, ir_c['fps'])

    profile = pipeline.start(rs_config)

    dep_sensor = profile.get_device().first_depth_sensor()
    if dep_sensor.supports(rs.option.visual_preset):
        dep_sensor.set_option(rs.option.visual_preset, 3)
    if dep_sensor.supports(rs.option.laser_power):
        dep_sensor.set_option(rs.option.laser_power, 0)

    P("\n  配置 RGB 传感器...")
    color_sensor = profile.get_device().first_color_sensor()
    rgb_ctrl = RGBController(color_sensor, CONFIG['RGB'])
    rgb_ctrl.apply_all()
    color_sensor.set_option(rs.option.enable_auto_exposure, 1)
    align = rs.align(rs.stream.color)

    P(f"  ✅ Pipeline 已启动")
    P(f"     RGB:   {rgb_c['width']}x{rgb_c['height']} @ {rgb_c['fps']}fps")
    P(f"     Depth: {depth_c['width']}x{depth_c['height']} @ {depth_c['fps']}fps")
    P(f"     IR:    {ir_c['width']}x{ir_c['height']} @ {ir_c['fps']}fps")

    P("\n[4/5] 准备目录...")
    dirs = create_output_dirs(output_dir)
    P("  目录已创建")

    # 预先准备下一个录制目录
    next_output_dir = get_next_output_dir(CONFIG['OUTPUT_BASE'], preset_key)
    next_dirs = create_output_dirs(next_output_dir)

    P("  预热 30 帧...", end='')
    for _ in range(30):
        pipeline.wait_for_frames()
    P(" ✅")

    P("\n[5/5] 就绪")
    P("  按键:")
    P("    [r]录制          [q]退出")
    P("    [+/-]曝光        [z/x]增益        [c/v]亮度")
    P("    [[]/]]对比度     [b/n]饱和度")
    P("    [a]自动/手动曝光 [w]自动/手动白平衡 [s/d]色温±200K")
    P("=" * 70)

    window_name = f"D455 v4.2 {'v1' if CONFIG['AUTO_EXTRACT'] else 'v2'} - {preset_key}"
    if CONFIG['SHOW_PREVIEW']:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

    state = 'idle'
    frame_count = 0
    start_time = None
    imu_saved = 0
    sync_mgr = FrameSyncManager()
    rgb_status = rgb_ctrl.get_status()
    hdf5_writer = None
    last_h5_path = None

    extract_lock = threading.Lock()
    extract_state = {
        "running": False,
        "done": False,
        "error": None,
        "output_dir": None,
        "h5_path": None,
        "cur": 0,
        "total": 0,
    }

    ir_placeholder = np.zeros((480, 848), dtype=np.uint8)
    dep_placeholder = np.zeros((480, 848), dtype=np.uint16)

    def _start_background_extract(h5_path: Path):
        def _progress(cur: int, total: int):
            with extract_lock:
                extract_state["cur"] = int(cur)
                extract_state["total"] = int(total)

        def _worker():
            with extract_lock:
                extract_state["running"] = True
                extract_state["done"] = False
                extract_state["error"] = None
                extract_state["output_dir"] = str(output_dir)
                extract_state["h5_path"] = str(h5_path)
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

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

    def _get_extract_status_line():
        with extract_lock:
            running = extract_state["running"]
            done = extract_state["done"]
            err = extract_state["error"]
            cur = int(extract_state["cur"] or 0)
            total = int(extract_state["total"] or 0)
        if running:
            if total > 0:
                pct = 100.0 * cur / max(total, 1)
                return f"Extracting: {cur}/{total} ({pct:.1f}%)"
            return "Extracting: ..."
        if done and err:
            return f"Extract failed: {err}"
        if done:
            return "Extract done"
        return None

    def stop_recording(reason="手动停止"):
        nonlocal state, hdf5_writer, last_h5_path, imu_saved, frame_count, start_time
        nonlocal output_dir, dirs, next_output_dir, next_dirs

        state = "idle"
        time.sleep(0.1)
        imu_collector.stop_recording()

        if hdf5_writer:
            last_h5_path = hdf5_writer.close()
            hdf5_writer = None

        imu_saved = finish_recording(dirs, imu_collector)

        et = time.time() - start_time if start_time else 0
        P(f"\n  ⏹ {reason}")
        P(f"  📊 图像:{frame_count}  IMU:{imu_saved}  时长:{et:.1f}s")

        if last_h5_path and Path(last_h5_path).exists():
            if CONFIG['AUTO_EXTRACT']:
                P("\n  🔄 后台提取全部帧并清理 HDF5...")
                _start_background_extract(Path(last_h5_path))
            else:
                size_mb = Path(last_h5_path).stat().st_size / 1024 / 1024
                P(f"  💾 HDF5 已保存: {last_h5_path} ({size_mb:.1f} MB)")
                P(f"  ℹ️  使用 'python run.py extract \"{last_h5_path}\"' 后期提取")
        else:
            P("  ⚠️ 无 HDF5 文件")

        # 准备下一个录制目录
        output_dir = next_output_dir
        dirs = next_dirs
        next_output_dir = get_next_output_dir(CONFIG['OUTPUT_BASE'], preset_key)
        next_dirs = create_output_dirs(next_output_dir)
        P(f"\n  📁 下次录制目录: {Path(output_dir).name}")

    try:
        while True:
            frameset = pipeline.wait_for_frames()

            ir1_frame = frameset.get_infrared_frame(1)
            ir2_frame = frameset.get_infrared_frame(2)

            aligned = align.process(frameset)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()

            if not all([color_frame, depth_frame, ir1_frame, ir2_frame]):
                continue

            should_save, ts_ns = sync_mgr.should_save(ir1_frame, color_frame)

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())
            ir1_image = np.asanyarray(ir1_frame.get_data())
            ir2_image = np.asanyarray(ir2_frame.get_data())

            if depth_image.ndim == 3:
                depth_image = depth_image[:, :, 0]

            if state == 'lead':
                elapsed_lead = time.time() - start_time
                if elapsed_lead >= CONFIG['IMU_LEAD_TIME']:
                    state = 'recording'
                    gc, ac = imu_collector.get_counts()
                    max_frames = int(CONFIG['DURATION'] * preset_config['rgb']['fps'] * 1.5)
                    hdf5_writer = HDF5Writer(output_dir, preset_config, max_frames)
                    P(f"  📸 图像录制开始 (HDF5模式  g={gc} a={ac})")

            if state == 'recording' and should_save:
                ok = hdf5_writer.write_frame(color_image, depth_image, ir1_image, ir2_image, ts_ns)
                if ok:
                    frame_count += 1
                else:
                    P("  ⚠️ HDF5 容器已满")
                    stop_recording("HDF5 容器已满，自动停止")

                elapsed = time.time() - start_time
                if (CONFIG['DURATION'] > 0 and elapsed >=
                        CONFIG['DURATION'] + CONFIG['IMU_LEAD_TIME']):
                    stop_recording("达到时长限制，自动停止")

            if frame_count % 60 == 0:
                rgb_status = rgb_ctrl.get_status()

            if CONFIG['SHOW_PREVIEW']:
                display = color_image.copy()
                gc, ac = imu_collector.get_counts()
                elapsed = time.time() - start_time if start_time else 0
                lead_rem = (max(0.0, CONFIG['IMU_LEAD_TIME'] - elapsed)
                            if state == 'lead' else 0.0)

                h5_label = f"HDF5: {frame_count}帧" if state == 'recording' else (
                    f"HDF5: {Path(last_h5_path).name}" if last_h5_path and not state == 'recording' else '')
                draw_ui(display, state, frame_count, gc, ac,
                        elapsed, preset_config['name'],
                        sync_mgr.dup_count, lead_rem,
                        rgb_status, ir1_image, depth_image,
                        extract_status=_get_extract_status_line(),
                        h5_info=h5_label,
                        output_dir=output_dir)

                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord('r'), ord('R')):
                    if state == 'idle':
                        state = 'lead'
                        frame_count = 0
                        start_time = time.time()
                        sync_mgr = FrameSyncManager()
                        imu_collector.start_recording()
                        P(f"\n  🔴 录制开始 "
                          f"(IMU 提前 {CONFIG['IMU_LEAD_TIME']}s)")

                    elif state == 'recording':
                        stop_recording("手动停止录制")

                elif key in (ord('q'), ord('Q'), 27):
                    if state == 'recording':
                        stop_recording("退出时停止录制")
                    P("\n  退出...")
                    break

                elif key in (ord('+'), ord('=')):
                    rgb_ctrl.exposure_up()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key == ord('-'):
                    rgb_ctrl.exposure_down()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key == ord('z'):
                    rgb_ctrl.gain_up()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key == ord('x'):
                    rgb_ctrl.gain_down()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key in (ord('a'), ord('A')):
                    rgb_ctrl.toggle_auto_exposure()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key == ord(']'):
                    rgb_ctrl.contrast_up()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key == ord('['):
                    rgb_ctrl.contrast_down()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key == ord('c'):
                    rgb_ctrl.brightness_down()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key == ord('v'):
                    rgb_ctrl.brightness_up()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key == ord('b'):
                    rgb_ctrl.saturation_down()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key == ord('n'):
                    rgb_ctrl.saturation_up()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key in (ord('w'), ord('W')):
                    rgb_ctrl.toggle_auto_white_balance()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key == ord('s'):
                    rgb_ctrl.wb_temp_down()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

                elif key == ord('d'):
                    rgb_ctrl.wb_temp_up()
                    rgb_status = rgb_ctrl.get_status()
                    save_rgb_params(rgb_ctrl.cfg)

    except KeyboardInterrupt:
        P("\n  中断")

    finally:
        if state == 'recording':
            stop_recording("finally 兜底停止")

        try:
            motion_sensor.stop()
            motion_sensor.close()
        except:
            pass
        try:
            pipeline.stop()
        except:
            pass
        if CONFIG['SHOW_PREVIEW']:
            cv2.destroyAllWindows()

    if frame_count == 0:
        out_dir = Path(output_dir)
        if out_dir.exists():
            P(f"\n  🗑️ 未开始录制，自动清理目录: {out_dir}")
            try:
                shutil.rmtree(out_dir)
            except Exception as e:
                P(f"  ⚠️ 清理失败: {e}")

    if frame_count > 0:
        P("\n" + "=" * 70)
        P("  生成配置文件...")
        device_info = get_device_info(profile)
        generate_yaml(output_dir, device_info, preset_config, preset_key)

        device_info['rgb_settings'] = rgb_ctrl.get_status()
        json_path = Path(output_dir) / 'camera_info.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(device_info, f, indent=2, ensure_ascii=False)
        P(f"  ✅ camera_info.json")
        P(f"     RGB: fx={device_info['color']['fx']:.2f} "
          f"fy={device_info['color']['fy']:.2f} "
          f"cx={device_info['color']['cx']:.2f} "
          f"cy={device_info['color']['cy']:.2f}")
        P(f"     IR:  fx={device_info['ir1']['fx']:.2f} "
          f"fy={device_info['ir1']['fy']:.2f}")

        et = time.time() - start_time if start_time else 0
        P(f"\n  📊 最终: 图像={frame_count}帧  "
          f"IMU={imu_saved}条  {et:.1f}s")
        P(f"  输出: {output_dir}")
        P("=" * 70)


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