"""直方图显示组件，基于 matplotlib 嵌入 PyQt5"""

import cv2
import numpy as np
from PyQt5.QtWidgets import QVBoxLayout, QWidget, QComboBox, QHBoxLayout
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class HistogramWidget(QWidget):
    """直方图显示组件：支持 RGB 三通道直方图及均衡化前后对比"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image = None
        self._equalized_image = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # 模式选择
        top_layout = QHBoxLayout()
        top_layout.addStretch()
        self._mode_combo = QComboBox()
        self._mode_combo.addItems(["RGB 直方图", "均衡化对比"])
        self._mode_combo.currentIndexChanged.connect(self.refresh)
        top_layout.addWidget(self._mode_combo)
        layout.addLayout(top_layout)

        # Matplotlib 画布
        self._figure = Figure(figsize=(5, 3), dpi=100)
        self._figure.set_tight_layout(True)
        self._canvas = FigureCanvas(self._figure)
        layout.addWidget(self._canvas)

    def set_image(self, img: np.ndarray, equalized: np.ndarray = None):
        """设置要显示的图像"""
        self._image = img.copy() if img is not None else None
        self._equalized_image = equalized.copy() if equalized is not None else None
        self.refresh()

    def refresh(self):
        """刷新直方图显示"""
        self._figure.clear()
        img = self._image

        if img is None:
            self._canvas.draw_idle()
            return

        mode = self._mode_combo.currentText()
        if mode == "RGB 直方图":
            self._draw_rgb_histogram(img)
        elif mode == "均衡化对比":
            self._draw_equalization_comparison(img)

        self._canvas.draw_idle()

    def _draw_rgb_histogram(self, img: np.ndarray):
        """绘制 RGB 三通道直方图"""
        if len(img.shape) == 2:
            # 灰度图
            ax = self._figure.add_subplot(111)
            hist = self._calc_hist(img)
            ax.plot(hist, color='gray', linewidth=1.5)
            ax.fill_between(range(256), hist, alpha=0.3, color='gray')
            ax.set_title("灰度直方图")
            ax.set_xlim([0, 255])
            ax.set_xlabel("像素值")
            ax.set_ylabel("频数")
        else:
            colors = [('r', 0), ('g', 1), ('b', 2)]
            labels = ['R (红)', 'G (绿)', 'B (蓝)']
            ax = self._figure.add_subplot(111)
            for color, channel in colors:
                hist = self._calc_hist(img[:, :, channel])
                ax.plot(hist, color=color, linewidth=1.2,
                        label=labels[colors.index((color, channel))])
            ax.set_title("RGB 三通道直方图")
            ax.set_xlim([0, 255])
            ax.set_xlabel("像素值")
            ax.set_ylabel("频数")
            ax.legend(fontsize=8)

    def _draw_equalization_comparison(self, img: np.ndarray):
        """绘制直方图均衡化前后对比"""
        eq_img = self._equalized_image
        gray = img if len(img.shape) == 2 else np.mean(img, axis=2).astype(np.uint8)

        ax1 = self._figure.add_subplot(121)
        hist_before = self._calc_hist(gray)
        ax1.plot(hist_before, color='blue', linewidth=1.2)
        ax1.fill_between(range(256), hist_before, alpha=0.3, color='blue')
        ax1.set_title("均衡化前")
        ax1.set_xlim([0, 255])
        ax1.set_xlabel("像素值")
        ax1.set_ylabel("频数")

        ax2 = self._figure.add_subplot(122)
        if eq_img is not None:
            eq_gray = (eq_img if len(eq_img.shape) == 2
                       else np.mean(eq_img, axis=2)).astype(np.uint8)
            hist_after = self._calc_hist(eq_gray)
        else:
            hist_after = self._calc_hist(cv2.equalizeHist(gray))
        ax2.plot(hist_after, color='red', linewidth=1.2)
        ax2.fill_between(range(256), hist_after, alpha=0.3, color='red')
        ax2.set_title("均衡化后")
        ax2.set_xlim([0, 255])
        ax2.set_xlabel("像素值")
        ax2.set_ylabel("频数")

    @staticmethod
    def _calc_hist(channel: np.ndarray) -> np.ndarray:
        """计算单通道直方图"""
        hist = np.bincount(channel.ravel(), minlength=256)
        # 归一化以便对比
        hist = hist / hist.sum() * 1000
        return hist
