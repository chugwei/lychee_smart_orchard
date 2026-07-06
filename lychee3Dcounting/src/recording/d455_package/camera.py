"""
荔枝计数系统 - RGB 传感器控制器模块
"""

import pyrealsense2 as rs


def P(msg, end='\n'):
    print(msg, end=end, flush=True)


class RGBController:
    RANGES = {
        'exposure':   (1,    10000, 5),
        'gain':       (0,    128,   8),
        'brightness': (-64,  64,    2),
        'contrast':   (0,    100,   5),
        'saturation': (0,    100,   5),
        'white_balance_temp': (2800, 6500, 200),
    }

    def __init__(self, color_sensor, cfg):
        self.sensor = color_sensor
        self.cfg    = cfg.copy()
        self._auto  = cfg['auto_exposure']
        self._exp_target = cfg.get('exposure', 200)

    def apply_all(self):
        s   = self.sensor
        cfg = self.cfg

        def _set(opt, val):
            try:
                if s.supports(opt):
                    s.set_option(opt, val)
            except Exception as e:
                P(f"  ⚠️ 设置失败: {e}")

        if cfg['auto_white_balance']:
            _set(rs.option.enable_auto_white_balance, 1)
        else:
            _set(rs.option.enable_auto_white_balance, 0)
            _set(rs.option.white_balance,
                 cfg.get('white_balance_temp', 5200))

        if cfg['auto_exposure']:
            _set(rs.option.enable_auto_exposure, 1)
            _set(rs.option.auto_exposure_priority,
                 cfg['auto_exposure_priority'])
        else:
            _set(rs.option.enable_auto_exposure, 0)
            _set(rs.option.exposure, cfg['exposure'])

        _set(rs.option.gain,       cfg['gain'])
        _set(rs.option.brightness, cfg['brightness'])
        _set(rs.option.contrast,   cfg['contrast'])
        _set(rs.option.saturation, cfg['saturation'])

        exp_str = '自动' if cfg['auto_exposure'] else f"{cfg['exposure']}us"
        wb_str  = '自动' if cfg['auto_white_balance'] else f"{cfg.get('white_balance_temp', 5200)}K"
        P(f"  ✅ RGB 传感器配置完成")
        P(f"     曝光: {exp_str}  白平衡: {wb_str}")
        P(f"     增益: {cfg['gain']}  亮度: {cfg['brightness']}  对比度: {cfg['contrast']}  饱和度: {cfg['saturation']}")

    def _get(self, opt):
        try:
            if self.sensor.supports(opt):
                return self.sensor.get_option(opt)
        except:
            pass
        return None

    def _set_opt(self, opt, val, name=''):
        try:
            if self.sensor.supports(opt):
                self.sensor.set_option(opt, val)
                P(f"  {name}: {val:.0f}")
                return True
        except Exception as e:
            P(f"  ⚠️ {name} 设置失败: {e}")
        return False

    def _clamp(self, val, key):
        mn, mx, _ = self.RANGES[key]
        return max(mn, min(mx, val))

    def exposure_up(self):
        actual_auto = bool(self._get(rs.option.enable_auto_exposure))
        if actual_auto:
            P("  当前自动曝光，按 [a] 切换为手动")
            return
        step = self.RANGES['exposure'][2]
        self._exp_target = self._clamp(self._exp_target + step, 'exposure')
        if self._set_opt(rs.option.exposure, self._exp_target, '曝光(us)'):
            self.cfg['exposure'] = self._exp_target

    def exposure_down(self):
        actual_auto = bool(self._get(rs.option.enable_auto_exposure))
        if actual_auto:
            P("  当前自动曝光，按 [a] 切换为手动")
            return
        step = self.RANGES['exposure'][2]
        self._exp_target = self._clamp(self._exp_target - step, 'exposure')
        if self._set_opt(rs.option.exposure, self._exp_target, '曝光(us)'):
            self.cfg['exposure'] = self._exp_target

    def gain_up(self):
        cur  = self._get(rs.option.gain) or self.cfg['gain']
        step = self.RANGES['gain'][2]
        new  = self._clamp(cur + step, 'gain')
        if self._set_opt(rs.option.gain, new, '增益'):
            self.cfg['gain'] = new

    def gain_down(self):
        cur  = self._get(rs.option.gain) or self.cfg['gain']
        step = self.RANGES['gain'][2]
        new  = self._clamp(cur - step, 'gain')
        if self._set_opt(rs.option.gain, new, '增益'):
            self.cfg['gain'] = new

    def toggle_auto_exposure(self):
        self._auto = not self._auto
        try:
            if self.sensor.supports(rs.option.enable_auto_exposure):
                self.sensor.set_option(
                    rs.option.enable_auto_exposure,
                    1 if self._auto else 0)
                if not self._auto:
                    cur = self._get(rs.option.exposure)
                    if cur:
                        self.cfg['exposure'] = cur
                        self._exp_target = cur

            mode_str   = '自动' if self._auto else '手动'
            exp_detail = ''
            if not self._auto:
                exp_detail = f"(当前曝光={int(self.cfg['exposure'])}us)"
            P(f"  曝光模式: {mode_str} {exp_detail}")

        except Exception as e:
            P(f"  ⚠️ 切换失败: {e}")

    def get_status(self):
        return {
            'auto':      bool(self._get(rs.option.enable_auto_exposure)),
            'exposure':  self._get(rs.option.exposure),
            'gain':      self._get(rs.option.gain),
            'contrast':  self._get(rs.option.contrast),
            'brightness': self._get(rs.option.brightness),
            'saturation': self._get(rs.option.saturation),
            'auto_wb':   self.cfg.get('auto_white_balance', True),
            'wb_temp':   self.cfg.get('white_balance_temp', 5200),
        }

    def contrast_up(self):
        cur  = self._get(rs.option.contrast) or self.cfg['contrast']
        step = self.RANGES['contrast'][2]
        new  = self._clamp(cur + step, 'contrast')
        if self._set_opt(rs.option.contrast, new, '对比度'):
            self.cfg['contrast'] = new

    def contrast_down(self):
        cur  = self._get(rs.option.contrast) or self.cfg['contrast']
        step = self.RANGES['contrast'][2]
        new  = self._clamp(cur - step, 'contrast')
        if self._set_opt(rs.option.contrast, new, '对比度'):
            self.cfg['contrast'] = new

    def brightness_up(self):
        cur  = self._get(rs.option.brightness) or self.cfg['brightness']
        step = self.RANGES['brightness'][2]
        new  = self._clamp(cur + step, 'brightness')
        if self._set_opt(rs.option.brightness, new, '亮度'):
            self.cfg['brightness'] = new

    def brightness_down(self):
        cur  = self._get(rs.option.brightness) or self.cfg['brightness']
        step = self.RANGES['brightness'][2]
        new  = self._clamp(cur - step, 'brightness')
        if self._set_opt(rs.option.brightness, new, '亮度'):
            self.cfg['brightness'] = new

    def saturation_up(self):
        cur  = self._get(rs.option.saturation) or self.cfg['saturation']
        step = self.RANGES['saturation'][2]
        new  = self._clamp(cur + step, 'saturation')
        if self._set_opt(rs.option.saturation, new, '饱和度'):
            self.cfg['saturation'] = new

    def saturation_down(self):
        cur  = self._get(rs.option.saturation) or self.cfg['saturation']
        step = self.RANGES['saturation'][2]
        new  = self._clamp(cur - step, 'saturation')
        if self._set_opt(rs.option.saturation, new, '饱和度'):
            self.cfg['saturation'] = new

    def toggle_auto_white_balance(self):
        awb = not self.cfg['auto_white_balance']
        self.cfg['auto_white_balance'] = awb
        try:
            if self.sensor.supports(rs.option.enable_auto_white_balance):
                self.sensor.set_option(
                    rs.option.enable_auto_white_balance,
                    1 if awb else 0)
                if not awb:
                    temp = self.cfg.get('white_balance_temp', 5200)
                    if self.sensor.supports(rs.option.white_balance):
                        self.sensor.set_option(
                            rs.option.white_balance, float(temp))
            mode_str = '自动' if awb else f"手动({self.cfg.get('white_balance_temp', 5200)}K)"
            P(f"  白平衡: {mode_str}")
        except Exception as e:
            P(f"  ⚠️ 白平衡切换失败: {e}")

    def wb_temp_up(self):
        if self.cfg['auto_white_balance']:
            P("  当前自动白平衡，按 [w] 切换为手动")
            return
        step = self.RANGES['white_balance_temp'][2]
        cur  = self.cfg.get('white_balance_temp', 5200)
        new  = self._clamp(cur + step, 'white_balance_temp')
        self.cfg['white_balance_temp'] = new
        if self._set_opt(rs.option.white_balance,
                         float(new), f'色温'):
            pass

    def wb_temp_down(self):
        if self.cfg['auto_white_balance']:
            P("  当前自动白平衡，按 [w] 切换为手动")
            return
        step = self.RANGES['white_balance_temp'][2]
        cur  = self.cfg.get('white_balance_temp', 5200)
        new  = self._clamp(cur - step, 'white_balance_temp')
        self.cfg['white_balance_temp'] = new
        if self._set_opt(rs.option.white_balance,
                         float(new), f'色温'):
            pass