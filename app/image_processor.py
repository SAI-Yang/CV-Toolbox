"""所有图像处理函数的封装。

每个函数返回处理后的图像，不修改原图。
支持撤销/重做操作（操作栈模式）。
"""

import numpy as np
import cv2
from typing import Callable, Optional, List, Tuple


class ImageProcessor:
    """图像处理器：封装所有图像操作，维护处理历史"""

    def __init__(self, max_history: int = 50):
        self._original: Optional[np.ndarray] = None
        # 历史记录: [(操作名称, 图像拷贝)]
        self._history: List[Tuple[str, np.ndarray]] = []
        self._history_index: int = -1
        self._max_history = max_history

    # ------------------------------------------------------------------
    # 历史管理
    # ------------------------------------------------------------------

    def load_image(self, img: np.ndarray) -> bool:
        """载入新图像，重置历史"""
        if img is None:
            return False
        self._original = img.copy()
        self._history = [("原始图像", img.copy())]
        self._history_index = 0
        return True

    def get_current_image(self) -> Optional[np.ndarray]:
        """返回当前处理的图像"""
        if 0 <= self._history_index < len(self._history):
            return self._history[self._history_index][1]
        return None

    def get_current_name(self) -> str:
        """返回当前操作名称"""
        if 0 <= self._history_index < len(self._history):
            return self._history[self._history_index][0]
        return ""

    def get_original_image(self) -> Optional[np.ndarray]:
        """返回原始图像"""
        return self._original

    def apply_operation(self, name: str, func: Callable, *args, **kwargs) -> Optional[np.ndarray]:
        """应用操作并记录到历史"""
        current = self.get_current_image()
        if current is None:
            return None

        # 执行操作
        result = func(current, *args, **kwargs)
        if result is None:
            return None

        # 丢弃当前位置之后的历史（新分支）
        self._history = self._history[:self._history_index + 1]

        # 添加到历史
        self._history.append((name, result.copy()))
        self._history_index += 1

        # 限制历史大小
        if len(self._history) > self._max_history:
            # 保留原始图像和最近的 N-1 条
            keep = 1 + self._max_history - 1
            self._history = [self._history[0]] + self._history[-(keep - 1):]
            self._history_index = len(self._history) - 1

        return result

    def push_state(self, name: str, image: np.ndarray) -> None:
        """直接推送一个已处理好的图像到历史栈（用于对话框外部处理）"""
        if image is None:
            return
        self._history = self._history[:self._history_index + 1]
        self._history.append((name, image.copy()))
        self._history_index += 1
        if len(self._history) > self._max_history:
            keep = 1 + self._max_history - 1
            self._history = [self._history[0]] + self._history[-(keep - 1):]
            self._history_index = len(self._history) - 1

    def undo(self) -> Tuple[Optional[np.ndarray], str]:
        """撤销，返回 (图像, 操作名称)"""
        if self._history_index > 0:
            self._history_index -= 1
            return self.get_current_image(), self.get_current_name()
        return self.get_current_image(), self.get_current_name()

    def redo(self) -> Tuple[Optional[np.ndarray], str]:
        """重做，返回 (图像, 操作名称)"""
        if self._history_index < len(self._history) - 1:
            self._history_index += 1
            return self.get_current_image(), self.get_current_name()
        return self.get_current_image(), self.get_current_name()

    def can_undo(self) -> bool:
        return self._history_index > 0

    def can_redo(self) -> bool:
        return self._history_index < len(self._history) - 1

    def get_history_count(self) -> int:
        return len(self._history)

    def get_history_index(self) -> int:
        return self._history_index

    def reset_to_original(self) -> Optional[np.ndarray]:
        """重置到原始图像"""
        if self._original is not None:
            self._history = [("原始图像", self._original.copy())]
            self._history_index = 0
            return self._original
        return None

    def get_history_list(self) -> List[str]:
        """返回所有历史步骤名称列表"""
        return [name for name, _ in self._history]

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_gray(img: np.ndarray) -> np.ndarray:
        """确保图像为灰度图（单通道），不修改原图"""
        if len(img.shape) == 2:
            return img
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    @staticmethod
    def _ensure_rgb(img: np.ndarray) -> np.ndarray:
        """确保图像为 RGB 三通道"""
        if len(img.shape) == 3 and img.shape[2] == 3:
            return img
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    @staticmethod
    def _kernel_from_size(k: int) -> int:
        """将核大小转为奇数且 >= 1"""
        if k < 1:
            return 1
        return k if k % 2 == 1 else k + 1

    # ------------------------------------------------------------------
    # 基础处理
    # ------------------------------------------------------------------

    def to_gray(self, img: np.ndarray) -> np.ndarray:
        """彩色转灰度"""
        return self._ensure_gray(img)

    def equalize_hist(self, img: np.ndarray) -> np.ndarray:
        """直方图均衡化（对灰度图操作；彩色图先转 YUV 再均衡 Y 分量）"""
        if len(img.shape) == 2:
            return cv2.equalizeHist(img)
        else:
            yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)

    def gamma_correction(self, img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
        """伽马校正: O = (I/255)^gamma * 255"""
        inv_gamma = 1.0 / max(gamma, 0.01)
        table = np.array([(i / 255.0) ** inv_gamma * 255
                          for i in range(256)], dtype=np.uint8)
        return cv2.LUT(img, table)

    # ------------------------------------------------------------------
    # 滤波
    # ------------------------------------------------------------------

    def blur_mean(self, img: np.ndarray, ksize: int = 3) -> np.ndarray:
        """均值滤波"""
        k = self._kernel_from_size(ksize)
        return cv2.blur(img, (k, k))

    def blur_gaussian(self, img: np.ndarray, ksize: int = 3, sigma: float = 1.0) -> np.ndarray:
        """高斯滤波"""
        k = self._kernel_from_size(ksize)
        return cv2.GaussianBlur(img, (k, k), sigma)

    def blur_median(self, img: np.ndarray, ksize: int = 3) -> np.ndarray:
        """中值滤波"""
        k = self._kernel_from_size(ksize)
        return cv2.medianBlur(img, k)

    def blur_bilateral(self, img: np.ndarray, d: int = 9,
                       sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
        """双边滤波（保边去噪）"""
        return cv2.bilateralFilter(img, d, sigma_color, sigma_space)

    def custom_filter(self, img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """自定义卷积核滤波"""
        return cv2.filter2D(img, -1, kernel)

    # ------------------------------------------------------------------
    # 边缘检测
    # ------------------------------------------------------------------

    def edge_sobel(self, img: np.ndarray, ksize: int = 3) -> np.ndarray:
        """Sobel 边缘检测（返回梯度幅值）"""
        gray = self._ensure_gray(img)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
        grad = cv2.magnitude(grad_x, grad_y)
        grad = np.clip(grad, 0, 255).astype(np.uint8)
        return grad

    def edge_canny(self, img: np.ndarray, low: float = 50,
                   high: float = 150, aperture: int = 3) -> np.ndarray:
        """Canny 边缘检测"""
        gray = self._ensure_gray(img)
        return cv2.Canny(gray, low, high, apertureSize=aperture)

    def edge_laplacian(self, img: np.ndarray, ksize: int = 3) -> np.ndarray:
        """Laplacian 边缘检测"""
        gray = self._ensure_gray(img)
        lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
        return np.clip(np.abs(lap), 0, 255).astype(np.uint8)

    def edge_roberts(self, img: np.ndarray) -> np.ndarray:
        """Roberts 边缘检测（自定义 Roberts 交叉梯度算子）"""
        gray = self._ensure_gray(img).astype(np.float64)
        kernel_x = np.array([[1, 0], [0, -1]], dtype=np.float64)
        kernel_y = np.array([[0, 1], [-1, 0]], dtype=np.float64)
        gx = cv2.filter2D(gray, -1, kernel_x)
        gy = cv2.filter2D(gray, -1, kernel_y)
        grad = np.sqrt(gx ** 2 + gy ** 2)
        return np.clip(grad, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # 形态学
    # ------------------------------------------------------------------

    def _morph(self, img: np.ndarray, op, ksize: int = 3,
               iterations: int = 1) -> np.ndarray:
        """形态学操作通用接口"""
        k = self._kernel_from_size(ksize)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        return cv2.morphologyEx(img, op, kernel, iterations=iterations)

    def morph_erode(self, img: np.ndarray, ksize: int = 3,
                    iterations: int = 1) -> np.ndarray:
        """腐蚀"""
        return self._morph(img, cv2.MORPH_ERODE, ksize, iterations)

    def morph_dilate(self, img: np.ndarray, ksize: int = 3,
                     iterations: int = 1) -> np.ndarray:
        """膨胀"""
        return self._morph(img, cv2.MORPH_DILATE, ksize, iterations)

    def morph_open(self, img: np.ndarray, ksize: int = 3,
                   iterations: int = 1) -> np.ndarray:
        """开运算（先腐蚀后膨胀）：去噪、分离粘连"""
        return self._morph(img, cv2.MORPH_OPEN, ksize, iterations)

    def morph_close(self, img: np.ndarray, ksize: int = 3,
                    iterations: int = 1) -> np.ndarray:
        """闭运算（先膨胀后腐蚀）：填充空洞、连接断裂"""
        return self._morph(img, cv2.MORPH_CLOSE, ksize, iterations)

    # ------------------------------------------------------------------
    # 特征检测
    # ------------------------------------------------------------------

    def corner_harris(self, img: np.ndarray, block_size: int = 2,
                      ksize: int = 3, k: float = 0.04) -> np.ndarray:
        """Harris 角点检测，返回在原图上标记角点的 RGB 图"""
        gray = self._ensure_gray(img)
        dst = cv2.cornerHarris(gray, block_size, ksize, k)
        # 膨胀角点以便显示
        dst = cv2.dilate(dst, None)
        # 在原图上标记
        rgb = self._ensure_rgb(img)
        rgb[dst > 0.01 * dst.max()] = [255, 0, 0]
        return rgb

    def feature_sift(self, img: np.ndarray) -> np.ndarray:
        """SIFT 特征检测并绘制关键点"""
        gray = self._ensure_gray(img)
        sift = cv2.SIFT_create()
        kp = sift.detect(gray, None)
        rgb = self._ensure_rgb(img)
        return cv2.drawKeypoints(rgb, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    def feature_orb(self, img: np.ndarray, nfeatures: int = 500) -> np.ndarray:
        """ORB 特征检测并绘制关键点"""
        gray = self._ensure_gray(img)
        orb = cv2.ORB_create(nfeatures=nfeatures)
        kp = orb.detect(gray, None)
        rgb = self._ensure_rgb(img)
        return cv2.drawKeypoints(rgb, kp, None, color=(0, 255, 0),
                                 flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # ------------------------------------------------------------------
    # 图像分割
    # ------------------------------------------------------------------

    def threshold_otsu(self, img: np.ndarray) -> np.ndarray:
        """大津法（OTSU）自适应阈值分割"""
        gray = self._ensure_gray(img)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    def watershed_segment(self, img: np.ndarray) -> np.ndarray:
        """分水岭算法分割，返回彩色标注图"""
        rgb = self._ensure_rgb(img)
        gray = self._ensure_gray(img)

        # 二值化
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 距离变换确定前景
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        _, fg = cv2.threshold(dist, 0.7 * dist.max(), 255, cv2.THRESH_BINARY)
        fg = np.uint8(fg)

        # 确定背景
        _, bg = cv2.threshold(binary, 0, 255, cv2.THRESH_BINARY)

        # 不确定区域 = 背景 - 前景
        unknown = cv2.subtract(bg, fg)

        # 标记连通分量
        _, markers = cv2.connectedComponents(fg)

        # 加 1 使背景不为 0（分水岭要求）
        markers = markers + 1
        markers[unknown == 255] = 0

        # 执行分水岭
        markers = cv2.watershed(rgb, markers)

        # 着色：将边界标记为红色，各区域随机着色
        result = rgb.copy()
        result[markers == -1] = [255, 0, 0]  # 边界为红色

        # 为每个区域随机着色（可选覆盖）
        overlay = np.zeros_like(rgb)
        for label in np.unique(markers):
            if label <= 1:  # 跳过背景和边界
                continue
            color = np.random.randint(30, 230, 3).tolist()
            overlay[markers == label] = color

        # 半透明叠加
        result = cv2.addWeighted(rgb, 0.6, overlay, 0.4, 0)
        # 再画边界
        result[markers == -1] = [255, 0, 0]

        return result

    # ------------------------------------------------------------------
    # 频域处理
    # ------------------------------------------------------------------

    def fft_analyze(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """FFT 分析：返回 (幅度谱图(对数), 相位谱图, 原始FFT数据)

        幅度谱可视化用 20*log(1+|shifted|)，适于显示。
        """
        gray = self._ensure_gray(img).astype(np.float64)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)
        phase = np.angle(fshift)

        # 幅度谱（对数缩放便于显示）
        magnitude_log = 20 * np.log(1 + magnitude)
        magnitude_log = (magnitude_log / magnitude_log.max() * 255).astype(np.uint8)

        # 相位谱归一化到 0-255
        phase_norm = ((phase + np.pi) / (2 * np.pi) * 255).astype(np.uint8)

        return magnitude_log, phase_norm, fshift

    def fft_filter(self, img: np.ndarray, filter_type: str = 'lowpass',
                   cutoff: float = 0.3, band_low: float = 0.1,
                   band_high: float = 0.3) -> np.ndarray:
        """FFT 频域滤波

        Args:
            img: 输入图像
            filter_type: 'lowpass' | 'highpass' | 'bandpass'
            cutoff: 低通/高通截止频率比例 (0~1)
            band_low: 带通下限
            band_high: 带通上限
        Returns:
            滤波后的图像
        """
        gray = self._ensure_gray(img).astype(np.float64)
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2

        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)

        # 构建掩码
        mask = np.zeros((rows, cols), np.float64)
        Y, X = np.ogrid[:rows, :cols]
        dist = np.sqrt((X - ccol) ** 2 + (Y - crow) ** 2)
        max_dist = np.sqrt(ccol ** 2 + crow ** 2)

        if filter_type == 'lowpass':
            mask[dist <= cutoff * max_dist] = 1
        elif filter_type == 'highpass':
            mask[dist > cutoff * max_dist] = 1
        elif filter_type == 'bandpass':
            r_low = band_low * max_dist
            r_high = band_high * max_dist
            mask[(dist >= r_low) & (dist <= r_high)] = 1
        else:
            raise ValueError(f"不支持的滤波类型: {filter_type}")

        # 应用滤波
        fshift_filtered = fshift * mask
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.clip(np.real(img_back), 0, 255).astype(np.uint8)

        return img_back

    def dct_transform(self, img: np.ndarray) -> np.ndarray:
        """DCT 变换与反变换（用于演示压缩效果）

        对每个 8x8 块保留前若干系数，其余置零。
        """
        gray = self._ensure_gray(img).astype(np.float64)

        # 分块 DCT
        h, w = gray.shape
        # 补齐到 8 的倍数
        ph = (8 - h % 8) % 8
        pw = (8 - w % 8) % 8
        if ph > 0 or pw > 0:
            gray = cv2.copyMakeBorder(gray, 0, ph, 0, pw, cv2.BORDER_REFLECT)
            h, w = gray.shape

        result = np.zeros_like(gray)

        for i in range(0, h, 8):
            for j in range(0, w, 8):
                block = gray[i:i + 8, j:j + 8]
                dct_block = cv2.dct(block)
                # 保留左上角低频系数（模拟压缩）
                dct_block[4:, :] = 0
                dct_block[:, 4:] = 0
                result[i:i + 8, j:j + 8] = cv2.idct(dct_block)

        result = np.clip(result, 0, 255).astype(np.uint8)
        # 裁剪回原尺寸
        result = result[:img.shape[0], :img.shape[1]]
        return result

    # ------------------------------------------------------------------
    # Hough 变换
    # ------------------------------------------------------------------

    def hough_lines(self, img: np.ndarray, rho: float = 1.0,
                    theta_deg: float = 1.0, threshold: int = 100) -> np.ndarray:
        """Hough 直线检测，返回在原图上绘制直线的 RGB 图"""
        gray = self._ensure_gray(img)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        theta = np.deg2rad(theta_deg)
        lines = cv2.HoughLines(edges, rho, theta, threshold)

        rgb = self._ensure_rgb(img)
        if lines is not None:
            for line in lines:
                r, t = line[0]
                a = np.cos(t)
                b = np.sin(t)
                x0 = a * r
                y0 = b * r
                x1 = int(x0 + 2000 * (-b))
                y1 = int(y0 + 2000 * (a))
                x2 = int(x0 - 2000 * (-b))
                y2 = int(y0 - 2000 * (a))
                cv2.line(rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
        return rgb

    def hough_circles(self, img: np.ndarray, dp: float = 1.2,
                      min_dist: float = 50, param1: float = 100,
                      param2: float = 30, min_radius: int = 10,
                      max_radius: int = 200) -> np.ndarray:
        """Hough 圆检测，返回在原图上绘制圆的 RGB 图"""
        gray = self._ensure_gray(img)
        blurred = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp, min_dist,
            param1=param1, param2=param2,
            minRadius=min_radius, maxRadius=max_radius
        )

        rgb = self._ensure_rgb(img)
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for circle in circles[0, :]:
                cx, cy, r = circle
                cv2.circle(rgb, (cx, cy), r, (0, 255, 0), 2)
                cv2.circle(rgb, (cx, cy), 2, (0, 0, 255), 3)
        return rgb

    # ------------------------------------------------------------------
    # 便捷方法（自动记录历史）
    # ------------------------------------------------------------------

    def apply_gray(self) -> Optional[np.ndarray]:
        """灰度化并记录历史"""
        return self.apply_operation("灰度化", self.to_gray)

    def apply_equalize_hist(self) -> Optional[np.ndarray]:
        """直方图均衡化并记录历史"""
        return self.apply_operation("直方图均衡化", self.equalize_hist)

    def apply_gamma_correction(self, gamma: float) -> Optional[np.ndarray]:
        """伽马校正并记录历史"""
        return self.apply_operation(f"伽马校正(g={gamma:.2f})",
                                    self.gamma_correction, gamma)

    def apply_blur_mean(self, ksize: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"均值滤波(k={ksize})",
                                    self.blur_mean, ksize)

    def apply_blur_gaussian(self, ksize: int, sigma: float) -> Optional[np.ndarray]:
        return self.apply_operation(f"高斯滤波(k={ksize},s={sigma:.1f})",
                                    self.blur_gaussian, ksize, sigma)

    def apply_blur_median(self, ksize: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"中值滤波(k={ksize})",
                                    self.blur_median, ksize)

    def apply_blur_bilateral(self, d: int, sc: float, ss: float) -> Optional[np.ndarray]:
        return self.apply_operation(f"双边滤波(d={d})",
                                    self.blur_bilateral, d, sc, ss)

    def apply_custom_filter(self, kernel: np.ndarray) -> Optional[np.ndarray]:
        return self.apply_operation("自定义滤波", self.custom_filter, kernel)

    def apply_edge_sobel(self, ksize: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"Sobel(k={ksize})", self.edge_sobel, ksize)

    def apply_edge_canny(self, low: float, high: float, aperture: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"Canny({low:.0f}-{high:.0f})",
                                    self.edge_canny, low, high, aperture)

    def apply_edge_laplacian(self, ksize: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"Laplacian(k={ksize})",
                                    self.edge_laplacian, ksize)

    def apply_edge_roberts(self) -> Optional[np.ndarray]:
        return self.apply_operation("Roberts", self.edge_roberts)

    def apply_morph_erode(self, ksize: int, iterations: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"腐蚀(k={ksize},n={iterations})",
                                    self.morph_erode, ksize, iterations)

    def apply_morph_dilate(self, ksize: int, iterations: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"膨胀(k={ksize},n={iterations})",
                                    self.morph_dilate, ksize, iterations)

    def apply_morph_open(self, ksize: int, iterations: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"开运算(k={ksize},n={iterations})",
                                    self.morph_open, ksize, iterations)

    def apply_morph_close(self, ksize: int, iterations: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"闭运算(k={ksize},n={iterations})",
                                    self.morph_close, ksize, iterations)

    def apply_corner_harris(self, block_size: int, ksize: int,
                            k_val: float) -> Optional[np.ndarray]:
        return self.apply_operation(f"Harris角点(b={block_size})",
                                    self.corner_harris, block_size, ksize, k_val)

    def apply_feature_sift(self) -> Optional[np.ndarray]:
        return self.apply_operation("SIFT特征", self.feature_sift)

    def apply_feature_orb(self, nfeatures: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"ORB特征(n={nfeatures})",
                                    self.feature_orb, nfeatures)

    def apply_threshold_otsu(self) -> Optional[np.ndarray]:
        return self.apply_operation("大津法阈值分割", self.threshold_otsu)

    def apply_watershed(self) -> Optional[np.ndarray]:
        return self.apply_operation("分水岭分割", self.watershed_segment)

    def apply_fft_filter(self, filter_type: str, cutoff: float,
                         band_low: float = 0.1, band_high: float = 0.3) -> Optional[np.ndarray]:
        return self.apply_operation(f"FFT{filter_type}(cut={cutoff:.2f})",
                                    self.fft_filter, filter_type, cutoff, band_low, band_high)

    def apply_dct(self) -> Optional[np.ndarray]:
        return self.apply_operation("DCT变换", self.dct_transform)

    def apply_hough_lines(self, rho: float, theta_deg: float,
                          threshold: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"Hough直线", self.hough_lines,
                                    rho, theta_deg, threshold)

    def apply_hough_circles(self, dp: float, min_dist: float,
                            param1: float, param2: float,
                            min_radius: int, max_radius: int) -> Optional[np.ndarray]:
        return self.apply_operation(f"Hough圆", self.hough_circles,
                                    dp, min_dist, param1, param2,
                                    min_radius, max_radius)
