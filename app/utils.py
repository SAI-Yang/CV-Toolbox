"""图像格式转换、文件对话框、缩略图生成等辅助函数"""

import os
import numpy as np
from PyQt5.QtWidgets import QFileDialog, QMessageBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt

# 支持的图像格式
SUPPORTED_FORMATS = {
    'bmp', 'dib', 'jpeg', 'jpg', 'jpe', 'jp2',
    'png', 'webp', 'tiff', 'tif', 'pbm', 'pgm', 'ppm',
    'pxm', 'pnm', 'sr', 'ras', 'exr', 'hdr',
}

# 文件对话框过滤器
IMAGE_FILTER = (
    "所有支持的图像 (*.bmp *.dib *.jpeg *.jpg *.jpe *.jp2 "
    "*.png *.webp *.tiff *.tif *.pbm *.pgm *.ppm "
    "*.pxm *.pnm *.sr *.ras *.exr *.hdr);;"
    "PNG (*.png);;JPEG (*.jpg *.jpeg *.jpe);;"
    "BMP (*.bmp);;TIFF (*.tiff *.tif);;所有文件 (*)"
)


def numpy_to_qpixmap(img: np.ndarray) -> QPixmap:
    """将 numpy 图像数组 (H,W,3 RGB 或 H,W 灰度) 转为 QPixmap"""
    if img is None:
        return QPixmap()

    if img.dtype != np.uint8:
        # 归一化到 0-255
        if img.max() > 0:
            img = (img / img.max() * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)

    height, width = img.shape[:2]

    if len(img.shape) == 2:
        # 灰度图
        qimg = QImage(img.data, width, height, width, QImage.Format_Grayscale8)
    elif img.shape[2] == 3:
        # RGB -> QImage (RGB888)
        qimg = QImage(img.data, width, height, width * 3, QImage.Format_RGB888)
    elif img.shape[2] == 4:
        # RGBA
        qimg = QImage(img.data, width, height, width * 4, QImage.Format_RGBA8888)
    else:
        raise ValueError(f"不支持的通道数: {img.shape[2]}")

    return QPixmap.fromImage(qimg)


def qpixmap_to_numpy(pixmap: QPixmap) -> np.ndarray:
    """将 QPixmap 转为 numpy 数组 (RGB)"""
    qimg = pixmap.toImage()
    width, height = qimg.width(), qimg.height()
    ptr = qimg.bits()
    ptr.setsize(height * width * 3)
    arr = np.frombuffer(ptr, np.uint8).reshape(height, width, 3)
    return arr  # RGB


def open_image_dialog(parent, title="打开图像") -> str:
    """打开图像文件对话框，返回选中文件路径；未选择返回 None"""
    path, _ = QFileDialog.getOpenFileName(
        parent, title, "", IMAGE_FILTER
    )
    return path if path else None


def save_image_dialog(parent, title="保存图像", default_name="output.png") -> str:
    """保存图像文件对话框，返回保存路径；未选择返回 None"""
    path, _ = QFileDialog.getSaveFileName(
        parent, title, default_name,
        "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp);;TIFF (*.tiff);;所有文件 (*)"
    )
    return path if path else None


def select_folder_dialog(parent, title="选择文件夹") -> str:
    """选择文件夹对话框"""
    path = QFileDialog.getExistingDirectory(parent, title)
    return path if path else None


def is_image_file(filename: str) -> bool:
    """检查文件名是否为支持的图像格式"""
    ext = os.path.splitext(filename)[1].lower().lstrip('.')
    return ext in SUPPORTED_FORMATS


def generate_thumbnail(img: np.ndarray, max_size: int = 200) -> np.ndarray:
    """生成缩略图，保持宽高比"""
    h, w = img.shape[:2]
    if max(h, w) <= max_size:
        return img.copy()
    scale = max_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    import cv2
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def show_error(parent, title: str, message: str):
    """显示错误对话框"""
    QMessageBox.critical(parent, title, message)


def show_info(parent, title: str, message: str):
    """显示信息对话框"""
    QMessageBox.information(parent, title, message)


def show_warning(parent, title: str, message: str):
    """显示警告对话框"""
    QMessageBox.warning(parent, title, message)


def rgba_to_rgb(img: np.ndarray) -> np.ndarray:
    """RGBA 转 RGB"""
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img
