"""每个算法的参数调节对话框。

滑块调节参数 + 实时预览效果。
"""

import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QSlider,
    QPushButton, QComboBox, QGroupBox, QGridLayout,
    QSpinBox, QDoubleSpinBox, QDialogButtonBox, QTextEdit,
    QWidget, QSizePolicy
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap

from app.utils import numpy_to_qpixmap


class BaseParamDialog(QDialog):
    """参数对话框基类

    提供实时预览机制：子类实现 _process() 和 _collect_params()。
    """

    def __init__(self, parent, title: str, image: np.ndarray,
                 preview_callback=None):
        super().__init__(parent)
        self._image = image.copy()
        self._preview_callback = preview_callback
        self._result = None

        self.setWindowTitle(title)
        self.setMinimumWidth(420)
        self.setModal(True)

        self._main_layout = QVBoxLayout(self)

        # 预览区域
        self._preview_label = QLabel()
        self._preview_label.setAlignment(Qt.AlignCenter)
        self._preview_label.setMinimumHeight(200)
        self._preview_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._preview_label.setStyleSheet(
            "QLabel { background-color: #1e1e1e; border: 1px solid #555; }")
        self._main_layout.addWidget(self._preview_label, 1)

        # 参数区域 — 由子类构建
        self._params_widget = QWidget()
        self._params_layout = QVBoxLayout(self._params_widget)
        self._params_layout.setContentsMargins(0, 8, 0, 0)
        self._build_params()
        self._main_layout.addWidget(self._params_widget)

        # 按钮
        btn_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self)
        btn_box.accepted.connect(self._on_accept)
        btn_box.rejected.connect(self.reject)
        self._main_layout.addWidget(btn_box)

        # 防抖定时器（避免频繁预览）
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(150)
        self._debounce.timeout.connect(self._do_preview)

        self._schedule_preview()

    def _build_params(self):
        """由子类重写，构建参数控件"""
        raise NotImplementedError

    def _collect_params(self) -> dict:
        """由子类重写，收集当前参数值"""
        raise NotImplementedError

    def _process(self, img: np.ndarray, params: dict) -> np.ndarray:
        """由子类重写，执行处理并返回结果"""
        raise NotImplementedError

    def _schedule_preview(self):
        """安排一次防抖预览"""
        self._debounce.start()

    def _do_preview(self):
        """执行预览"""
        try:
            params = self._collect_params()
            result = self._process(self._image, params)
            self._result = result

            # 更新预览图
            h, w = result.shape[:2]
            max_h = 300
            if h > max_h:
                scale = max_h / h
                nw, nh = int(w * scale), int(h * scale)
                import cv2
                preview = cv2.resize(result, (nw, nh),
                                     interpolation=cv2.INTER_AREA)
            else:
                preview = result
            qp = numpy_to_qpixmap(preview)
            self._preview_label.setPixmap(qp)

            # 外部预览回调
            if self._preview_callback:
                self._preview_callback(result)
        except Exception as e:
            self._preview_label.setText(f"预览错误: {str(e)}")

    def _on_accept(self):
        """确认时执行最终处理"""
        self._do_preview()
        self.accept()

    def get_result(self) -> np.ndarray:
        """获取处理结果"""
        return self._result

    # ---------- 辅助控件 ----------

    def _add_slider(self, layout, label: str, min_v: int, max_v: int,
                    default: int, step: int = 1, slot=None) -> QSlider:
        """添加整数滑块"""
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(80)
        row.addWidget(lbl)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_v, max_v)
        slider.setValue(default)
        slider.setSingleStep(step)
        slider.setPageStep(step * 10)
        value_label = QLabel(str(default))
        value_label.setFixedWidth(40)
        value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(slider, 1)
        row.addWidget(value_label)

        def _on_change(val):
            value_label.setText(str(val))
            if slot:
                slot(val)
            self._schedule_preview()

        slider.valueChanged.connect(_on_change)
        layout.addLayout(row)
        return slider

    def _add_double_slider(self, layout, label: str, min_v: float, max_v: float,
                           default: float, decimals: int = 2, step: float = 0.1,
                           slot=None) -> QSlider:
        """添加浮点数滑块（内部用整数）"""
        mult = 10 ** decimals
        imin = int(min_v * mult)
        imax = int(max_v * mult)
        idef = int(default * mult)

        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(80)
        row.addWidget(lbl)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(imin, imax)
        slider.setValue(idef)
        slider.setSingleStep(max(1, int(step * mult)))
        value_label = QLabel(f"{default:.{decimals}f}")
        value_label.setFixedWidth(60)
        value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(slider, 1)
        row.addWidget(value_label)

        def _on_change(val):
            fval = val / mult
            value_label.setText(f"{fval:.{decimals}f}")
            if slot:
                slot(fval)
            self._schedule_preview()

        slider.valueChanged.connect(_on_change)
        layout.addLayout(row)
        return slider

    def _add_spinbox(self, layout, label: str, min_v: int, max_v: int,
                     default: int, slot=None) -> QSpinBox:
        """添加整数微调框"""
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(80)
        row.addWidget(lbl)
        spin = QSpinBox()
        spin.setRange(min_v, max_v)
        spin.setValue(default)
        row.addWidget(spin, 1)

        def _on_change(val):
            if slot:
                slot(val)
            self._schedule_preview()

        spin.valueChanged.connect(_on_change)
        layout.addLayout(row)
        return spin

    def _add_double_spinbox(self, layout, label: str, min_v: float, max_v: float,
                            default: float, decimals: int = 2,
                            step: float = 0.1, slot=None) -> QDoubleSpinBox:
        """添加浮点数微调框"""
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(80)
        row.addWidget(lbl)
        spin = QDoubleSpinBox()
        spin.setRange(min_v, max_v)
        spin.setValue(default)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        row.addWidget(spin, 1)

        def _on_change(val):
            if slot:
                slot(val)
            self._schedule_preview()

        spin.valueChanged.connect(_on_change)
        layout.addLayout(row)
        return spin

    def _add_combobox(self, layout, label: str, items: list,
                      default_index: int = 0, slot=None) -> QComboBox:
        """添加下拉框"""
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(80)
        row.addWidget(lbl)
        combo = QComboBox()
        for item in items:
            combo.addItem(item)
        combo.setCurrentIndex(default_index)
        row.addWidget(combo, 1)

        def _on_change(idx):
            if slot:
                slot(idx)
            self._schedule_preview()

        combo.currentIndexChanged.connect(_on_change)
        layout.addLayout(row)
        return combo


# ======================================================================
# 具体参数对话框
# ======================================================================

class GammaDialog(BaseParamDialog):
    def __init__(self, parent, image, preview_callback=None):
        super().__init__(parent, "伽马校正", image, preview_callback)

    def _build_params(self):
        self._gamma_slider = self._add_double_slider(
            self._params_layout, "伽马值 γ", 0.1, 5.0, 1.0, 2, 0.1)

    def _collect_params(self) -> dict:
        val = self._gamma_slider.value() / 100
        return {'gamma': val}

    def _process(self, img, params):
        inv_gamma = 1.0 / max(params['gamma'], 0.01)
        table = np.array([(i / 255.0) ** inv_gamma * 255
                          for i in range(256)], dtype=np.uint8)
        import cv2
        return cv2.LUT(img, table)


class BlurDialog(BaseParamDialog):
    """均值/高斯/中值/双边滤波共享对话框"""

    FILTER_TYPES = {
        "均值滤波": "mean",
        "高斯滤波": "gaussian",
        "中值滤波": "median",
        "双边滤波": "bilateral",
    }

    def __init__(self, parent, image, filter_type="mean",
                 preview_callback=None):
        self._filter_type = filter_type
        super().__init__(parent, f"{filter_type} 参数", image, preview_callback)

    def _build_params(self):
        self._type_combo = self._add_combobox(
            self._params_layout, "类型",
            list(self.FILTER_TYPES.keys()),
            default_index=0, slot=self._on_type_change
        )
        self._ksize_spin = self._add_spinbox(
            self._params_layout, "核大小", 1, 31, 3,
            slot=lambda v: None)
        self._sigma_spin = self._add_double_spinbox(
            self._params_layout, "Sigma", 0.1, 10.0, 1.0,
            slot=lambda v: None)
        # 双边滤波专用
        self._d_spin = self._add_spinbox(
            self._params_layout, "d", 1, 50, 9,
            slot=lambda v: None)
        self._sc_spin = self._add_double_spinbox(
            self._params_layout, "SigmaColor", 1, 200, 75, 1, 1,
            slot=lambda v: None)
        self._ss_spin = self._add_double_spinbox(
            self._params_layout, "SigmaSpace", 1, 200, 75, 1, 1,
            slot=lambda v: None)

        self._update_visibility()

    def _on_type_change(self, idx):
        self._filter_type = list(self.FILTER_TYPES.values())[idx]
        self._update_visibility()
        self._schedule_preview()

    def _update_visibility(self):
        is_bilateral = (self._filter_type == "bilateral")
        self._sigma_spin.parent().setVisible(
            self._filter_type == "gaussian")
        self._d_spin.parent().setVisible(is_bilateral)
        self._sc_spin.parent().setVisible(is_bilateral)
        self._ss_spin.parent().setVisible(is_bilateral)

    def _get_ksize(self):
        k = self._ksize_spin.value()
        return k if k % 2 == 1 else k + 1

    def _collect_params(self) -> dict:
        return {
            'type': self._filter_type,
            'ksize': self._get_ksize(),
            'sigma': self._sigma_spin.value(),
            'd': self._d_spin.value(),
            'sigma_color': self._sc_spin.value(),
            'sigma_space': self._ss_spin.value(),
        }

    def _process(self, img, params):
        import cv2
        ft = params['type']
        if ft == 'mean':
            return cv2.blur(img, (params['ksize'], params['ksize']))
        elif ft == 'gaussian':
            return cv2.GaussianBlur(img, (params['ksize'], params['ksize']),
                                    params['sigma'])
        elif ft == 'median':
            return cv2.medianBlur(img, params['ksize'])
        elif ft == 'bilateral':
            return cv2.bilateralFilter(img, params['d'],
                                       params['sigma_color'],
                                       params['sigma_space'])
        return img


class CustomFilterDialog(BaseParamDialog):
    """自定义卷积核对话框"""

    PRESETS = {
        "锐化": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32),
        "边缘检测": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),
        "浮雕": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32),
        "模糊": np.ones((3, 3), dtype=np.float32) / 9,
        "高斯模糊": np.array([
            [1, 2, 1], [2, 4, 2], [1, 2, 1]
        ], dtype=np.float32) / 16,
        "水平 Sobel": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),
        "垂直 Sobel": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),
    }

    def __init__(self, parent, image, preview_callback=None):
        self._kernel = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32)
        super().__init__(parent, "自定义卷积核", image, preview_callback)

    def _build_params(self):
        self._preset_combo = self._add_combobox(
            self._params_layout, "预设",
            ["自定义"] + list(self.PRESETS.keys()),
            slot=self._on_preset)
        self._kernel_edit = QTextEdit()
        self._kernel_edit.setMaximumHeight(100)
        self._kernel_edit.setPlainText("0 0 0\n0 1 0\n0 0 0")
        self._kernel_edit.textChanged.connect(self._schedule_preview)
        self._params_layout.addWidget(self._kernel_edit)

    def _on_preset(self, idx):
        if idx == 0:
            return
        name = list(self.PRESETS.keys())[idx - 1]
        k = self.PRESETS[name]
        lines = []
        for row in k:
            lines.append(" ".join(f"{v:.2f}" for v in row))
        self._kernel_edit.setPlainText("\n".join(lines))

    def _parse_kernel(self) -> np.ndarray:
        text = self._kernel_edit.toPlainText().strip()
        rows = text.split("\n")
        data = []
        for row in rows:
            parts = row.strip().split()
            if parts:
                data.append([float(p) for p in parts])
        if data:
            return np.array(data, dtype=np.float32)

        return np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32)

    def _collect_params(self) -> dict:
        return {'kernel': self._parse_kernel()}

    def _process(self, img, params):
        import cv2
        return cv2.filter2D(img, -1, params['kernel'])


class CannyDialog(BaseParamDialog):
    """Canny 边缘检测对话框"""

    def __init__(self, parent, image, preview_callback=None):
        super().__init__(parent, "Canny 边缘检测", image, preview_callback)

    def _build_params(self):
        self._low_slider = self._add_slider(
            self._params_layout, "低阈值", 0, 255, 50,
            slot=lambda v: None)
        self._high_slider = self._add_slider(
            self._params_layout, "高阈值", 0, 255, 150,
            slot=lambda v: None)
        self._aperture_combo = self._add_combobox(
            self._params_layout, "Sobel核",
            ["3x3", "5x5", "7x7"], default_index=0)

    def _collect_params(self) -> dict:
        return {
            'low': float(self._low_slider.value()),
            'high': float(self._high_slider.value()),
            'aperture': [3, 5, 7][self._aperture_combo.currentIndex()],
        }

    def _process(self, img, params):
        import cv2
        gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return cv2.Canny(gray, params['low'], params['high'],
                         apertureSize=params['aperture'])


class SobelDialog(BaseParamDialog):
    def __init__(self, parent, image, preview_callback=None):
        super().__init__(parent, "Sobel 边缘检测", image, preview_callback)

    def _build_params(self):
        self._ksize_combo = self._add_combobox(
            self._params_layout, "核大小",
            ["1x1", "3x3", "5x5", "7x7"], default_index=1)

    def _collect_params(self) -> dict:
        return {'ksize': [1, 3, 5, 7][self._ksize_combo.currentIndex()]}

    def _process(self, img, params):
        import cv2
        gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        ksize = params['ksize'] if params['ksize'] >= 3 else 1
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
        grad = cv2.magnitude(gx, gy)
        return np.clip(grad, 0, 255).astype(np.uint8)


class LaplacianDialog(BaseParamDialog):
    def __init__(self, parent, image, preview_callback=None):
        super().__init__(parent, "Laplacian 边缘检测", image, preview_callback)

    def _build_params(self):
        self._ksize_combo = self._add_combobox(
            self._params_layout, "核大小",
            ["1x1", "3x3", "5x5", "7x7"], default_index=1)

    def _collect_params(self) -> dict:
        return {'ksize': [1, 3, 5, 7][self._ksize_combo.currentIndex()]}

    def _process(self, img, params):
        import cv2
        gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        ks = params['ksize'] if params['ksize'] >= 3 else 1
        lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=ks)
        return np.clip(np.abs(lap), 0, 255).astype(np.uint8)


class MorphDialog(BaseParamDialog):
    def __init__(self, parent, image, operation="腐蚀",
                 preview_callback=None):
        self._operation = operation
        super().__init__(parent, f"{operation} 参数", image, preview_callback)

    def _build_params(self):
        self._ksize_spin = self._add_spinbox(
            self._params_layout, "核大小", 1, 31, 3,
            slot=lambda v: None)
        self._iter_spin = self._add_spinbox(
            self._params_layout, "迭代次数", 1, 10, 1,
            slot=lambda v: None)

    def _collect_params(self) -> dict:
        return {'ksize': self._ksize_spin.value(), 'iterations': self._iter_spin.value()}

    def _process(self, img, params):
        import cv2
        k = params['ksize']
        k = k if k % 2 == 1 else k + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        op_map = {
            "腐蚀": cv2.MORPH_ERODE, "膨胀": cv2.MORPH_DILATE,
            "开运算": cv2.MORPH_OPEN, "闭运算": cv2.MORPH_CLOSE,
        }
        op = op_map.get(self._operation, cv2.MORPH_ERODE)
        return cv2.morphologyEx(img, op, kernel, iterations=params['iterations'])


class HarrisDialog(BaseParamDialog):
    def __init__(self, parent, image, preview_callback=None):
        super().__init__(parent, "Harris 角点检测", image, preview_callback)

    def _build_params(self):
        self._block_spin = self._add_spinbox(
            self._params_layout, "Block Size", 2, 31, 2)
        self._ksize_spin = self._add_spinbox(
            self._params_layout, "Sobel核", 3, 15, 3)
        self._k_spin = self._add_double_spinbox(
            self._params_layout, "k 值", 0.01, 0.2, 0.04, 3, 0.01)

    def _collect_params(self) -> dict:
        return {
            'block_size': self._block_spin.value(),
            'ksize': self._ksize_spin.value(),
            'k': self._k_spin.value(),
        }

    def _process(self, img, params):
        import cv2
        gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        ks = params['ksize'] if params['ksize'] % 2 == 1 else params['ksize'] + 1
        dst = cv2.cornerHarris(gray, params['block_size'], ks, params['k'])
        dst = cv2.dilate(dst, None)
        rgb = img if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        result = rgb.copy()
        result[dst > 0.01 * dst.max()] = [255, 0, 0]
        return result


class ORBDialog(BaseParamDialog):
    def __init__(self, parent, image, preview_callback=None):
        super().__init__(parent, "ORB 特征检测", image, preview_callback)

    def _build_params(self):
        self._nfeatures = self._add_spinbox(
            self._params_layout, "特征点数", 10, 5000, 500)

    def _collect_params(self) -> dict:
        return {'nfeatures': self._nfeatures.value()}

    def _process(self, img, params):
        import cv2
        gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        orb = cv2.ORB_create(nfeatures=params['nfeatures'])
        kp = orb.detect(gray, None)
        rgb = img if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return cv2.drawKeypoints(rgb, kp, None, color=(0, 255, 0),
                                 flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)


class FFTFilterDialog(BaseParamDialog):
    def __init__(self, parent, image, preview_callback=None):
        super().__init__(parent, "FFT 频域滤波", image, preview_callback)

    def _build_params(self):
        self._type_combo = self._add_combobox(
            self._params_layout, "类型",
            ["低通 (Low-pass)", "高通 (High-pass)", "带通 (Band-pass)"],
            slot=self._on_type_change)
        self._cutoff_slider = self._add_double_slider(
            self._params_layout, "截止比例", 0.02, 0.98, 0.3, 2, 0.02)
        self._band_low = self._add_double_slider(
            self._params_layout, "带通下限", 0.02, 0.48, 0.1, 2, 0.02)
        self._band_high = self._add_double_slider(
            self._params_layout, "带通上限", 0.1, 0.98, 0.4, 2, 0.02)
        self._update_visibility()

    def _on_type_change(self, idx):
        self._update_visibility()

    def _update_visibility(self):
        is_bandpass = self._type_combo.currentIndex() == 2
        self._band_low.parent().setVisible(is_bandpass)
        self._band_high.parent().setVisible(is_bandpass)

    def _collect_params(self) -> dict:
        idx = self._type_combo.currentIndex()
        types = ['lowpass', 'highpass', 'bandpass']
        return {
            'filter_type': types[idx],
            'cutoff': self._cutoff_slider.value() / 100,
            'band_low': self._band_low.value() / 100,
            'band_high': self._band_high.value() / 100,
        }

    def _process(self, img, params):
        import cv2
        import numpy as np
        gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = gray.astype(np.float64)
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2

        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)

        mask = np.zeros((rows, cols), np.float64)
        Y, X = np.ogrid[:rows, :cols]
        dist = np.sqrt((X - ccol) ** 2 + (Y - crow) ** 2)
        max_dist = np.sqrt(ccol ** 2 + crow ** 2)

        ft = params['filter_type']
        if ft == 'lowpass':
            mask[dist <= params['cutoff'] * max_dist] = 1
        elif ft == 'highpass':
            mask[dist > params['cutoff'] * max_dist] = 1
        elif ft == 'bandpass':
            rl = params['band_low'] * max_dist
            rh = params['band_high'] * max_dist
            mask[(dist >= rl) & (dist <= rh)] = 1

        fshift_filtered = fshift * mask
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        return np.clip(np.real(img_back), 0, 255).astype(np.uint8)


class HoughLinesDialog(BaseParamDialog):
    def __init__(self, parent, image, preview_callback=None):
        super().__init__(parent, "Hough 直线检测", image, preview_callback)

    def _build_params(self):
        self._rho_spin = self._add_double_spinbox(
            self._params_layout, "ρ 步长", 0.5, 5.0, 1.0, 1, 0.5)
        self._theta_spin = self._add_double_spinbox(
            self._params_layout, "θ 步长(°)", 0.5, 5.0, 1.0, 1, 0.5)
        self._thresh_slider = self._add_slider(
            self._params_layout, "阈值", 10, 500, 100)

    def _collect_params(self) -> dict:
        return {
            'rho': self._rho_spin.value(),
            'theta_deg': self._theta_spin.value(),
            'threshold': self._thresh_slider.value(),
        }

    def _process(self, img, params):
        import cv2
        import numpy as np
        gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        theta = np.deg2rad(params['theta_deg'])
        lines = cv2.HoughLines(edges, params['rho'], theta, params['threshold'])
        rgb = img if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        result = rgb.copy()
        if lines is not None:
            for line in lines:
                r, t = line[0]
                a, b = np.cos(t), np.sin(t)
                x0, y0 = a * r, b * r
                x1 = int(x0 + 2000 * (-b))
                y1 = int(y0 + 2000 * a)
                x2 = int(x0 - 2000 * (-b))
                y2 = int(y0 - 2000 * a)
                cv2.line(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
        return result


class HoughCirclesDialog(BaseParamDialog):
    def __init__(self, parent, image, preview_callback=None):
        super().__init__(parent, "Hough 圆检测", image, preview_callback)

    def _build_params(self):
        self._dp_spin = self._add_double_spinbox(
            self._params_layout, "dp", 1.0, 3.0, 1.2, 1, 0.1)
        self._mindist_spin = self._add_spinbox(
            self._params_layout, "最小距离", 10, 500, 50)
        self._param1_slider = self._add_slider(
            self._params_layout, "Param1", 10, 500, 100)
        self._param2_slider = self._add_slider(
            self._params_layout, "Param2", 10, 200, 30)
        self._minr_spin = self._add_spinbox(
            self._params_layout, "最小半径", 1, 500, 10)
        self._maxr_spin = self._add_spinbox(
            self._params_layout, "最大半径", 10, 1000, 200)

    def _collect_params(self) -> dict:
        return {
            'dp': self._dp_spin.value(),
            'min_dist': float(self._mindist_spin.value()),
            'param1': float(self._param1_slider.value()),
            'param2': float(self._param2_slider.value()),
            'min_radius': self._minr_spin.value(),
            'max_radius': self._maxr_spin.value(),
        }

    def _process(self, img, params):
        import cv2
        import numpy as np
        gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        blurred = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, params['dp'], params['min_dist'],
            param1=params['param1'], param2=params['param2'],
            minRadius=params['min_radius'], maxRadius=params['max_radius']
        )
        rgb = img if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        result = rgb.copy()
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for c in circles[0, :]:
                cv2.circle(result, (c[0], c[1]), c[2], (0, 255, 0), 2)
                cv2.circle(result, (c[0], c[1]), 2, (0, 0, 255), 3)
        return result


# ======================================================================
# 对话框工厂
# ======================================================================

DIALOG_MAP = {
    'gamma': GammaDialog,
    'blur': BlurDialog,
    'custom_filter': CustomFilterDialog,
    'canny': CannyDialog,
    'sobel': SobelDialog,
    'laplacian': LaplacianDialog,
    'morph': MorphDialog,
    'harris': HarrisDialog,
    'orb': ORBDialog,
    'fft_filter': FFTFilterDialog,
    'hough_lines': HoughLinesDialog,
    'hough_circles': HoughCirclesDialog,
}


def open_param_dialog(parent, operation: str, image: np.ndarray,
                      preview_callback=None, **kwargs) -> np.ndarray:
    """打开参数调节对话框，返回处理结果（取消返回 None）

    Args:
        parent: 父窗口
        operation: 操作类型 ('gamma', 'blur', 'canny', ...)
        image: 当前图像
        preview_callback: 实时预览回调
        **kwargs: 传递给对话框的额外参数
    """
    if operation not in DIALOG_MAP:
        raise ValueError(f"未知的操作类型: {operation}")

    dlg_cls = DIALOG_MAP[operation]
    dlg = dlg_cls(parent, image, preview_callback, **kwargs)

    if dlg.exec_() == QDialog.Accepted:
        return dlg.get_result()
    return None
