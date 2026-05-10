"""批量处理对话框。

选择输入/输出文件夹，组合多个处理步骤，多线程执行不卡 UI。
"""

import os
import traceback
import numpy as np
import cv2
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QListWidget, QListWidgetItem, QGroupBox, QProgressBar,
    QMessageBox, QFileDialog, QComboBox, QSpinBox, QDoubleSpinBox,
    QWidget, QGridLayout, QCheckBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal

from app.utils import (
    open_image_dialog, select_folder_dialog, is_image_file,
    show_info, show_error
)


class BatchWorker(QThread):
    """后台批量处理线程"""

    progress = pyqtSignal(int, int, str)  # current, total, filename
    finished = pyqtSignal(int, int)  # success_count, fail_count
    error = pyqtSignal(str)

    def __init__(self, input_dir: str, output_dir: str,
                 steps: list, image_exts: set):
        super().__init__()
        self._input_dir = input_dir
        self._output_dir = output_dir
        self._steps = steps  # [(op_name, params), ...]
        self._image_exts = image_exts

    def run(self):
        try:
            files = [
                f for f in os.listdir(self._input_dir)
                if is_image_file(f)
            ]
            total = len(files)
            success = 0
            fail = 0

            for i, filename in enumerate(files):
                if self.isInterruptionRequested():
                    break

                self.progress.emit(i + 1, total, filename)

                try:
                    path = os.path.join(self._input_dir, filename)
                    img = cv2.imread(path)
                    if img is None:
                        fail += 1
                        continue
                    # OpenCV BGR -> RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                    # 依次应用每个处理步骤
                    for op_name, params in self._steps:
                        img = self._apply_step(img, op_name, params)
                        if img is None:
                            raise ValueError(f"步骤 '{op_name}' 返回空")

                    # 保存结果
                    out_path = os.path.join(self._output_dir, filename)
                    # RGB -> BGR for cv2.imwrite
                    out_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(out_path, out_bgr)
                    success += 1
                except Exception as e:
                    fail += 1
                    self.error.emit(f"{filename}: {str(e)}")

            self.finished.emit(success, fail)
        except Exception as e:
            self.error.emit(f"批量处理异常: {str(e)}")
            self.finished.emit(0, 0)

    def _apply_step(self, img: np.ndarray, op_name: str,
                    params: dict) -> np.ndarray:
        """应用单个处理步骤"""
        if op_name == "灰度化":
            if len(img.shape) == 3:
                return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            return img
        elif op_name == "直方图均衡化":
            if len(img.shape) == 2:
                return cv2.equalizeHist(img)
            yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
        elif op_name == "伽马校正":
            gamma = params.get('gamma', 1.0)
            inv = 1.0 / max(gamma, 0.01)
            table = np.array([(i / 255.0) ** inv * 255
                              for i in range(256)], dtype=np.uint8)
            return cv2.LUT(img, table)
        elif op_name == "均值滤波":
            k = params.get('ksize', 3)
            k = k if k % 2 == 1 else k + 1
            return cv2.blur(img, (k, k))
        elif op_name == "高斯滤波":
            k = params.get('ksize', 3)
            k = k if k % 2 == 1 else k + 1
            s = params.get('sigma', 1.0)
            return cv2.GaussianBlur(img, (k, k), s)
        elif op_name == "中值滤波":
            k = params.get('ksize', 3)
            k = k if k % 2 == 1 else k + 1
            return cv2.medianBlur(img, k)
        elif op_name == "Sobel 边缘检测":
            gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            k = params.get('ksize', 3)
            k = k if k >= 3 else 3
            k = k if k % 2 == 1 else k + 1
            gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
            gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
            grad = cv2.magnitude(gx, gy)
            return np.clip(grad, 0, 255).astype(np.uint8)
        elif op_name == "Canny 边缘检测":
            gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            low = params.get('low', 50)
            high = params.get('high', 150)
            return cv2.Canny(gray, low, high)
        elif op_name == "腐蚀":
            k = params.get('ksize', 3)
            k = k if k % 2 == 1 else k + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
            iters = params.get('iterations', 1)
            return cv2.erode(img, kernel, iterations=iters)
        elif op_name == "膨胀":
            k = params.get('ksize', 3)
            k = k if k % 2 == 1 else k + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
            iters = params.get('iterations', 1)
            return cv2.dilate(img, kernel, iterations=iters)
        elif op_name == "FFT 低通滤波":
            return self._fft_single(img, 'lowpass', params.get('cutoff', 0.3))
        elif op_name == "FFT 高通滤波":
            return self._fft_single(img, 'highpass', params.get('cutoff', 0.3))
        elif op_name == "大津法阈值分割":
            gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return binary
        return img

    def _fft_single(self, img, ftype, cutoff):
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
        if ftype == 'lowpass':
            mask[dist <= cutoff * max_dist] = 1
        else:
            mask[dist > cutoff * max_dist] = 1
        fshift_filtered = fshift * mask
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        return np.clip(np.real(img_back), 0, 255).astype(np.uint8)


class BatchProcessorDialog(QDialog):
    """批量处理对话框"""

    # 可用的处理步骤
    AVAILABLE_STEPS = [
        "灰度化", "直方图均衡化", "伽马校正",
        "均值滤波", "高斯滤波", "中值滤波",
        "Sobel 边缘检测", "Canny 边缘检测",
        "腐蚀", "膨胀",
        "FFT 低通滤波", "FFT 高通滤波",
        "大津法阈值分割",
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("批量处理")
        self.setMinimumSize(600, 500)

        layout = QVBoxLayout(self)

        # --- 文件夹选择 ---
        dir_group = QGroupBox("文件夹选择")
        dir_layout = QGridLayout(dir_group)

        dir_layout.addWidget(QLabel("输入文件夹:"), 0, 0)
        self._input_label = QLabel("未选择")
        self._input_label.setStyleSheet("color: #888;")
        dir_layout.addWidget(self._input_label, 0, 1)
        btn_input = QPushButton("浏览...")
        btn_input.clicked.connect(self._select_input)
        dir_layout.addWidget(btn_input, 0, 2)

        dir_layout.addWidget(QLabel("输出文件夹:"), 1, 0)
        self._output_label = QLabel("未选择")
        self._output_label.setStyleSheet("color: #888;")
        dir_layout.addWidget(self._output_label, 1, 1)
        btn_output = QPushButton("浏览...")
        btn_output.clicked.connect(self._select_output)
        dir_layout.addWidget(btn_output, 1, 2)

        layout.addWidget(dir_group)

        # --- 处理流程 ---
        flow_group = QGroupBox("处理流程")
        flow_layout = QVBoxLayout(flow_group)

        step_row = QHBoxLayout()
        self._step_combo = QComboBox()
        self._step_combo.addItems(self.AVAILABLE_STEPS)
        step_row.addWidget(self._step_combo, 1)

        btn_add = QPushButton("添加步骤")
        btn_add.clicked.connect(self._add_step)
        step_row.addWidget(btn_add)

        btn_remove = QPushButton("移除选中")
        btn_remove.clicked.connect(self._remove_step)
        step_row.addWidget(btn_remove)

        btn_clear = QPushButton("清空")
        btn_clear.clicked.connect(self._steps_list.clear)
        step_row.addWidget(btn_clear)

        flow_layout.addLayout(step_row)

        self._steps_list = QListWidget()
        self._steps_list.setMinimumHeight(150)
        flow_layout.addWidget(self._steps_list)

        # 步进参数（折叠在列表下方）
        self._step_params_group = QGroupBox("步骤参数（选中步骤后设置）")
        params_layout = QVBoxLayout(self._step_params_group)

        # 伽马值
        gamma_row = QHBoxLayout()
        gamma_row.addWidget(QLabel("伽马值:"))
        self._gamma_spin = QDoubleSpinBox()
        self._gamma_spin.setRange(0.1, 5.0)
        self._gamma_spin.setValue(1.0)
        self._gamma_spin.setSingleStep(0.1)
        gamma_row.addWidget(self._gamma_spin)
        params_layout.addLayout(gamma_row)

        # 核大小 + Sigma
        ksize_row = QHBoxLayout()
        ksize_row.addWidget(QLabel("核大小:"))
        self._ksize_spin = QSpinBox()
        self._ksize_spin.setRange(1, 31)
        self._ksize_spin.setValue(3)
        ksize_row.addWidget(self._ksize_spin)
        ksize_row.addWidget(QLabel("Sigma:"))
        self._sigma_spin = QDoubleSpinBox()
        self._sigma_spin.setRange(0.1, 10.0)
        self._sigma_spin.setValue(1.0)
        ksize_row.addWidget(self._sigma_spin)
        params_layout.addLayout(ksize_row)

        # Canny 阈值
        canny_row = QHBoxLayout()
        canny_row.addWidget(QLabel("低阈值:"))
        self._canny_low = QSpinBox()
        self._canny_low.setRange(0, 255)
        self._canny_low.setValue(50)
        canny_row.addWidget(self._canny_low)
        canny_row.addWidget(QLabel("高阈值:"))
        self._canny_high = QSpinBox()
        self._canny_high.setRange(0, 255)
        self._canny_high.setValue(150)
        canny_row.addWidget(self._canny_high)
        params_layout.addLayout(canny_row)

        # FFT 截止
        fft_row = QHBoxLayout()
        fft_row.addWidget(QLabel("截止比例:"))
        self._fft_cutoff = QDoubleSpinBox()
        self._fft_cutoff.setRange(0.02, 0.98)
        self._fft_cutoff.setValue(0.3)
        self._fft_cutoff.setSingleStep(0.05)
        self._fft_cutoff.setDecimals(2)
        fft_row.addWidget(self._fft_cutoff)
        params_layout.addLayout(fft_row)

        # 迭代次数
        iter_row = QHBoxLayout()
        iter_row.addWidget(QLabel("迭代次数:"))
        self._iter_spin = QSpinBox()
        self._iter_spin.setRange(1, 10)
        self._iter_spin.setValue(1)
        iter_row.addWidget(self._iter_spin)
        params_layout.addLayout(iter_row)

        layout.addWidget(flow_group)
        layout.addWidget(self._step_params_group)

        # --- 进度 ---
        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        self._status_label = QLabel("就绪")
        layout.addWidget(self._status_label)

        # --- 操作按钮 ---
        btn_layout = QHBoxLayout()
        self._start_btn = QPushButton("开始处理")
        self._start_btn.clicked.connect(self._start_batch)
        self._start_btn.setEnabled(False)
        btn_layout.addWidget(self._start_btn)

        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.close)
        btn_layout.addWidget(btn_close)
        layout.addLayout(btn_layout)

        self._input_dir = ""
        self._output_dir = ""
        self._worker = None

    def _select_input(self):
        d = select_folder_dialog(self, "选择输入文件夹")
        if d:
            self._input_dir = d
            self._input_label.setText(d)
            self._input_label.setStyleSheet("")
            self._update_start_btn()

    def _select_output(self):
        d = select_folder_dialog(self, "选择输出文件夹")
        if d:
            self._output_dir = d
            self._output_label.setText(d)
            self._output_label.setStyleSheet("")
            self._update_start_btn()

    def _update_start_btn(self):
        ok = bool(self._input_dir) and bool(self._output_dir) and self._steps_list.count() > 0
        self._start_btn.setEnabled(ok)

    def _add_step(self):
        name = self._step_combo.currentText()
        params = self._get_step_params(name)
        display = name
        if params:
            param_str = ", ".join(f"{k}={v}" for k, v in params.items())
            display = f"{name} [{param_str}]"
        item = QListWidgetItem(display)
        item.setData(Qt.UserRole, (name, params))
        self._steps_list.addItem(item)
        self._update_start_btn()

    def _remove_step(self):
        row = self._steps_list.currentRow()
        if row >= 0:
            self._steps_list.takeItem(row)
            self._update_start_btn()

    def _get_step_params(self, name: str) -> dict:
        if name == "伽马校正":
            return {'gamma': self._gamma_spin.value()}
        elif name in ("均值滤波", "高斯滤波", "中值滤波"):
            return {'ksize': self._ksize_spin.value(),
                    'sigma': self._sigma_spin.value()}
        elif name == "Canny 边缘检测":
            return {'low': self._canny_low.value(),
                    'high': self._canny_high.value()}
        elif name in ("FFT 低通滤波", "FFT 高通滤波"):
            return {'cutoff': self._fft_cutoff.value()}
        elif name in ("腐蚀", "膨胀"):
            return {'ksize': self._ksize_spin.value(),
                    'iterations': self._iter_spin.value()}
        return {}

    def _start_batch(self):
        if not self._input_dir or not self._output_dir:
            return

        steps = []
        for i in range(self._steps_list.count()):
            item = self._steps_list.item(i)
            name, params = item.data(Qt.UserRole)
            steps.append((name, params))

        if not steps:
            show_info(self, "提示", "请至少添加一个处理步骤")
            return

        # 确保输出目录存在
        os.makedirs(self._output_dir, exist_ok=True)

        self._start_btn.setEnabled(False)
        self._progress_bar.setVisible(True)
        self._progress_bar.setValue(0)
        self._status_label.setText("正在处理...")

        self._worker = BatchWorker(
            self._input_dir, self._output_dir, steps, set())
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, current, total, filename):
        self._progress_bar.setMaximum(total)
        self._progress_bar.setValue(current)
        self._status_label.setText(f"处理中 ({current}/{total}): {filename}")

    def _on_finished(self, success, fail):
        self._progress_bar.setValue(self._progress_bar.maximum())
        self._status_label.setText(f"完成: 成功 {success}, 失败 {fail}")
        self._start_btn.setEnabled(True)

        if fail == 0:
            show_info(self, "批量处理完成",
                      f"成功处理 {success} 张图片")

    def _on_error(self, msg):
        pass  # 错误信息已在 worker 中记录

    def closeEvent(self, event):
        if self._worker and self._worker.isRunning():
            self._worker.requestInterruption()
            self._worker.wait(2000)
        event.accept()
