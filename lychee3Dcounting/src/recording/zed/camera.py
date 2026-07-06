"""
荔枝计数系统 - ZED2 相机设置控制器模块
"""

import pyzed.sl as sl


def P(msg, end='\n'):
    print(msg, end=end, flush=True)


class ZEDCameraController:
    RANGES = {
        'exposure':   (0,    100,  5),
        'gain':       (0,    100,  5),
        'brightness': (0,    8,    1),
        'contrast':   (0,    8,    1),
        'saturation': (0,    8,    1),
        'sharpness':  (0,    8,    1),
        'white_balance_temp': (2800, 6500, 200),
    }

    def __init__(self, zed, cfg):
        self.zed = zed
        self.cfg = cfg.copy()
        self._auto_exp = cfg.get('auto_exposure', True)
        self._auto_wb = cfg.get('auto_white_balance', True)

    def apply_all(self):
        zed = self.zed
        cfg = self.cfg

        def _set(setting, val):
            try:
                err = zed.set_camera_settings(setting, int(val))
                if err != sl.ERROR_CODE.SUCCESS:
                    P(f"  [!] Setting failed: {err}")
            except Exception as e:
                P(f"  [!] Setting failed: {e}")

        if cfg['auto_exposure']:
            _set(sl.VIDEO_SETTINGS.AEC_AGC, 1)
        else:
            _set(sl.VIDEO_SETTINGS.AEC_AGC, 0)
            _set(sl.VIDEO_SETTINGS.EXPOSURE, cfg['exposure'])
            _set(sl.VIDEO_SETTINGS.GAIN, cfg['gain'])

        if cfg['auto_white_balance']:
            _set(sl.VIDEO_SETTINGS.WHITEBALANCE_AUTO, 1)
        else:
            _set(sl.VIDEO_SETTINGS.WHITEBALANCE_AUTO, 0)
            _set(sl.VIDEO_SETTINGS.WHITEBALANCE_TEMPERATURE, cfg['white_balance_temp'])

        _set(sl.VIDEO_SETTINGS.BRIGHTNESS, cfg['brightness'])
        _set(sl.VIDEO_SETTINGS.CONTRAST, cfg['contrast'])
        _set(sl.VIDEO_SETTINGS.SATURATION, cfg['saturation'])
        _set(sl.VIDEO_SETTINGS.SHARPNESS, cfg['sharpness'])

        exp_str = '自动' if cfg['auto_exposure'] else f"{cfg['exposure']}"
        wb_str = '自动' if cfg['auto_white_balance'] else f"{cfg['white_balance_temp']}K"
        P(f"  OK ZED2 camera configured")
        P(f"     曝光: {exp_str}  白平衡: {wb_str}")
        P(f"     增益: {cfg['gain']}  亮度: {cfg['brightness']}  对比度: {cfg['contrast']}  饱和度: {cfg['saturation']}  锐度: {cfg['sharpness']}")

    def _get(self, setting):
        try:
            val = self.zed.get_camera_settings(setting)
            if isinstance(val, sl.ERROR_CODE):
                return None
            return val
        except:
            return None

    def _clamp(self, val, key):
        mn, mx, _ = self.RANGES[key]
        return max(mn, min(mx, val))

    def exposure_up(self):
        if self._auto_exp:
            P("  当前自动曝光，按 [a] 切换为手动")
            return
        step = self.RANGES['exposure'][2]
        cur = self.cfg.get('exposure', 50)
        new = self._clamp(cur + step, 'exposure')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.EXPOSURE, int(new))
        self.cfg['exposure'] = new
        P(f"  曝光: {new}")

    def exposure_down(self):
        if self._auto_exp:
            P("  当前自动曝光，按 [a] 切换为手动")
            return
        step = self.RANGES['exposure'][2]
        cur = self.cfg.get('exposure', 50)
        new = self._clamp(cur - step, 'exposure')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.EXPOSURE, int(new))
        self.cfg['exposure'] = new
        P(f"  曝光: {new}")

    def gain_up(self):
        if self._auto_exp:
            P("  当前自动增益，按 [a] 切换为手动")
            return
        step = self.RANGES['gain'][2]
        cur = self.cfg.get('gain', 50)
        new = self._clamp(cur + step, 'gain')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.GAIN, int(new))
        self.cfg['gain'] = new
        P(f"  增益: {new}")

    def gain_down(self):
        if self._auto_exp:
            P("  当前自动增益，按 [a] 切换为手动")
            return
        step = self.RANGES['gain'][2]
        cur = self.cfg.get('gain', 50)
        new = self._clamp(cur - step, 'gain')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.GAIN, int(new))
        self.cfg['gain'] = new
        P(f"  增益: {new}")

    def toggle_auto_exposure(self):
        self._auto_exp = not self._auto_exp
        if self._auto_exp:
            self.zed.set_camera_settings(sl.VIDEO_SETTINGS.AEC_AGC, 1)
        else:
            self.zed.set_camera_settings(sl.VIDEO_SETTINGS.AEC_AGC, 0)
            cur_exp = self._get(sl.VIDEO_SETTINGS.EXPOSURE)
            cur_gain = self._get(sl.VIDEO_SETTINGS.GAIN)
            if cur_exp is not None:
                self.cfg['exposure'] = cur_exp
            if cur_gain is not None:
                self.cfg['gain'] = cur_gain
        mode_str = '自动' if self._auto_exp else '手动'
        P(f"  曝光模式: {mode_str}")

    def toggle_auto_white_balance(self):
        self._auto_wb = not self._auto_wb
        self.cfg['auto_white_balance'] = self._auto_wb
        if self._auto_wb:
            self.zed.set_camera_settings(sl.VIDEO_SETTINGS.WHITEBALANCE_AUTO, 1)
        else:
            self.zed.set_camera_settings(sl.VIDEO_SETTINGS.WHITEBALANCE_AUTO, 0)
            temp = self.cfg.get('white_balance_temp', 4600)
            self.zed.set_camera_settings(sl.VIDEO_SETTINGS.WHITEBALANCE_TEMPERATURE, int(temp))
        mode_str = '自动' if self._auto_wb else f"手动({self.cfg.get('white_balance_temp', 4600)}K)"
        P(f"  白平衡: {mode_str}")

    def brightness_up(self):
        step = self.RANGES['brightness'][2]
        cur = self.cfg.get('brightness', 4)
        new = self._clamp(cur + step, 'brightness')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.BRIGHTNESS, int(new))
        self.cfg['brightness'] = new
        P(f"  亮度: {new}")

    def brightness_down(self):
        step = self.RANGES['brightness'][2]
        cur = self.cfg.get('brightness', 4)
        new = self._clamp(cur - step, 'brightness')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.BRIGHTNESS, int(new))
        self.cfg['brightness'] = new
        P(f"  亮度: {new}")

    def contrast_up(self):
        step = self.RANGES['contrast'][2]
        cur = self.cfg.get('contrast', 4)
        new = self._clamp(cur + step, 'contrast')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.CONTRAST, int(new))
        self.cfg['contrast'] = new
        P(f"  对比度: {new}")

    def contrast_down(self):
        step = self.RANGES['contrast'][2]
        cur = self.cfg.get('contrast', 4)
        new = self._clamp(cur - step, 'contrast')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.CONTRAST, int(new))
        self.cfg['contrast'] = new
        P(f"  对比度: {new}")

    def saturation_up(self):
        step = self.RANGES['saturation'][2]
        cur = self.cfg.get('saturation', 4)
        new = self._clamp(cur + step, 'saturation')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.SATURATION, int(new))
        self.cfg['saturation'] = new
        P(f"  饱和度: {new}")

    def saturation_down(self):
        step = self.RANGES['saturation'][2]
        cur = self.cfg.get('saturation', 4)
        new = self._clamp(cur - step, 'saturation')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.SATURATION, int(new))
        self.cfg['saturation'] = new
        P(f"  饱和度: {new}")

    def sharpness_up(self):
        step = self.RANGES['sharpness'][2]
        cur = self.cfg.get('sharpness', 4)
        new = self._clamp(cur + step, 'sharpness')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.SHARPNESS, int(new))
        self.cfg['sharpness'] = new
        P(f"  锐度: {new}")

    def sharpness_down(self):
        step = self.RANGES['sharpness'][2]
        cur = self.cfg.get('sharpness', 4)
        new = self._clamp(cur - step, 'sharpness')
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.SHARPNESS, int(new))
        self.cfg['sharpness'] = new
        P(f"  锐度: {new}")

    def wb_temp_up(self):
        if self._auto_wb:
            P("  当前自动白平衡，按 [w] 切换为手动")
            return
        step = self.RANGES['white_balance_temp'][2]
        cur = self.cfg.get('white_balance_temp', 4600)
        new = self._clamp(cur + step, 'white_balance_temp')
        self.cfg['white_balance_temp'] = new
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.WHITEBALANCE_TEMPERATURE, int(new))
        P(f"  色温: {new}K")

    def wb_temp_down(self):
        if self._auto_wb:
            P("  当前自动白平衡，按 [w] 切换为手动")
            return
        step = self.RANGES['white_balance_temp'][2]
        cur = self.cfg.get('white_balance_temp', 4600)
        new = self._clamp(cur - step, 'white_balance_temp')
        self.cfg['white_balance_temp'] = new
        self.zed.set_camera_settings(sl.VIDEO_SETTINGS.WHITEBALANCE_TEMPERATURE, int(new))
        P(f"  色温: {new}K")

    def get_status(self):
        return {
            'auto': self._auto_exp,
            'exposure': self._get(sl.VIDEO_SETTINGS.EXPOSURE),
            'gain': self._get(sl.VIDEO_SETTINGS.GAIN),
            'brightness': self._get(sl.VIDEO_SETTINGS.BRIGHTNESS),
            'contrast': self._get(sl.VIDEO_SETTINGS.CONTRAST),
            'saturation': self._get(sl.VIDEO_SETTINGS.SATURATION),
            'sharpness': self._get(sl.VIDEO_SETTINGS.SHARPNESS),
            'auto_wb': self._auto_wb,
            'wb_temp': self.cfg.get('white_balance_temp', 4600),
        }
