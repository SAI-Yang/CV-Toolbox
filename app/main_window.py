"""主窗口：菜单栏、工具栏、双面板显示、状态栏、快捷键"""

import os
import time
import numpy as np
import cv2
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QAction, QToolBar, QStatusBar, QSplitter, QGraphicsView,
    QGraphicsScene, QGraphicsPixmapItem, QFileDialog, QMessageBox,
    QDockWidget, QSlider, QPushButton, QMenu, QApplication,
    QSizePolicy, QFrame, QDialog
)
from PyQt5.QtGui import (
    QPixmap, QImage, QKeySequence, QWheelEvent, QMouseEvent,
    QPainter, QFont, QColor
)
from PyQt5.QtCore import Qt, QRectF, pyqtSignal, QPointF, QTimer

from app.image_processor import ImageProcessor
from app.param_dialogs import GammaDialog
from app.batch_processor import BatchProcessorDialog
from app.histogram_widget import HistogramWidget
from app.utils import (
    numpy_to_qpixmap, open_image_dialog, save_image_dialog,
    show_info, show_warning, show_error
)


# ======================================================================
# 图像显示控件
# ======================================================================

class ImageViewer(QGraphicsView):
    """图像显示控件：缩放、平移、像素值读取"""

    mouse_moved = pyqtSignal(int, int, object)  # x, y, pixel_value
    zoom_changed = pyqtSignal(float)  # zoom factor

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)

        self._image = None  # 原始 numpy 图像
        self._zoom_factor = 1.0
        self._fit_on_load = True

        # 视图设置
        self.setRenderHints(
            QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.SmartViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setStyleSheet("QGraphicsView { border: none; background-color: #1e1e1e; }")

        # 用于点击重置缩放
        self._last_scene_rect = QRectF()

    def set_image(self, img: np.ndarray):
        """显示图像"""
        self._image = img.copy() if img is not None else None
        if img is not None:
            qp = numpy_to_qpixmap(img)
            self._pixmap_item.setPixmap(qp)
            self._scene.setSceneRect(qp.rect())
            if self._fit_on_load:
                self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
                self._zoom_factor = 1.0
        else:
            self._pixmap_item.setPixmap(QPixmap())
            self._scene.setSceneRect(QRectF())
            self._zoom_factor = 1.0

    def get_image(self) -> np.ndarray:
        return self._image

    def get_pixmap(self) -> QPixmap:
        return self._pixmap_item.pixmap()

    def set_fit_on_load(self, enabled: bool):
        self._fit_on_load = enabled

    # ---- 缩放 ----

    def zoom_in(self):
        self._apply_zoom(1.25)

    def zoom_out(self):
        self._apply_zoom(0.8)

    def zoom_fit(self):
        if self._pixmap_item.pixmap().isNull():
            return
        self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
        self._zoom_factor = 1.0
        self.zoom_changed.emit(self._zoom_factor)

    def zoom_actual(self):
        """实际大小 (100%)"""
        self.resetTransform()
        self._zoom_factor = 1.0
        self.zoom_changed.emit(self._zoom_factor)

    def _apply_zoom(self, factor: float):
        self._zoom_factor *= factor
        self.scale(factor, factor)
        self.zoom_changed.emit(self._zoom_factor)

    def wheelEvent(self, event: QWheelEvent):
        """滚轮缩放"""
        if event.modifiers() == Qt.ControlModifier:
            factor = 1.15 if event.angleDelta().y() > 0 else 0.85
            self._apply_zoom(factor)
            event.accept()
        else:
            super().wheelEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        """鼠标移动时发送像素值"""
        super().mouseMoveEvent(event)
        if self._image is not None:
            scene_pos = self.mapToScene(event.pos())
            x, y = int(scene_pos.x()), int(scene_pos.y())
            if 0 <= x < self._image.shape[1] and 0 <= y < self._image.shape[0]:
                pixel = self._image[y, x]
                self.mouse_moved.emit(x, y, pixel)

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        """双击恢复适应视图"""
        self.zoom_fit()
        super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # 保持适应视图（如果没有手动缩放太多）
        if self._zoom_factor < 0.1:
            self.zoom_fit()


# ======================================================================
# 主窗口
# ======================================================================

class MainWindow(QMainWindow):
    """计算机视觉桌面工具箱主窗口"""

    RECENT_FILE_MAX = 8

    def __init__(self):
        super().__init__()
        self._processor = ImageProcessor()
        self._recent_files = []
        self._current_filepath = None
        self._space_pressed = False
        self._processing = False  # 防止重入

        self._init_ui()
        self._init_shortcuts()
        self._update_title()
        self._update_undo_redo()

    # ==================================================================
    # UI 初始化
    # ==================================================================

    def _init_ui(self):
        self.setWindowTitle("CV Toolbox - 计算机视觉工具箱")
        self.setMinimumSize(1200, 700)
        self.setGeometry(100, 100, 1400, 850)

        # ---- 中央控件：双面板分割 ----
        self._splitter = QSplitter(Qt.Horizontal)

        # 左：原始图像
        self._orig_view = ImageViewer()
        self._orig_label = QLabel("原始图像")
        self._orig_label.setAlignment(Qt.AlignCenter)
        self._orig_label.setStyleSheet(
            "QLabel { background-color: #2d2d2d; color: #aaa; padding: 4px; font-weight: bold; }")
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        left_layout.addWidget(self._orig_label)
        left_layout.addWidget(self._orig_view, 1)
        self._splitter.addWidget(left_widget)

        # 右：处理后图像
        self._proc_view = ImageViewer()
        self._proc_label = QLabel("处理后图像")
        self._proc_label.setAlignment(Qt.AlignCenter)
        self._proc_label.setStyleSheet(
            "QLabel { background-color: #2d2d2d; color: #aaa; padding: 4px; font-weight: bold; }")
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        right_layout.addWidget(self._proc_label)
        right_layout.addWidget(self._proc_view, 1)
        self._splitter.addWidget(right_widget)

        self._splitter.setSizes([600, 600])
        self.setCentralWidget(self._splitter)

        # 鼠标跟踪
        self._orig_view.mouse_moved.connect(self._on_mouse_moved)
        self._proc_view.mouse_moved.connect(self._on_mouse_moved)

        # ---- 直方图 Dock ----
        self._hist_dock = QDockWidget("直方图", self)
        self._hist_dock.setAllowedAreas(
            Qt.RightDockWidgetArea | Qt.BottomDockWidgetArea)
        self._hist_widget = HistogramWidget()
        self._hist_dock.setWidget(self._hist_widget)
        self.addDockWidget(Qt.RightDockWidgetArea, self._hist_dock)
        self._hist_dock.hide()

        # ---- 菜单栏 ----
        self._create_menus()

        # ---- 工具栏 ----
        self._create_toolbar()

        # ---- 状态栏 ----
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._pixel_label = QLabel("像素: ---")
        self._size_label = QLabel("尺寸: ---")
        self._zoom_label = QLabel("缩放: 100%")
        self._time_label = QLabel("耗时: ---")
        self._status_bar.addWidget(self._pixel_label)
        self._status_bar.addPermanentWidget(self._size_label)
        self._status_bar.addPermanentWidget(self._zoom_label)
        self._status_bar.addPermanentWidget(self._time_label)

        self._orig_view.zoom_changed.connect(
            lambda z: self._zoom_label.setText(f"缩放: {z*100:.0f}%"))
        self._proc_view.zoom_changed.connect(
            lambda z: self._zoom_label.setText(f"缩放: {z*100:.0f}%"))

    # ==================================================================
    # 菜单
    # ==================================================================

    def _create_menus(self):
        menubar = self.menuBar()

        # ---- 文件 ----
        file_menu = menubar.addMenu("文件(&F)")
        self._act_open = file_menu.addAction("打开... (&O)")
        self._act_open.setShortcut("Ctrl+O")
        self._act_open.triggered.connect(self._open_image)

        self._act_save = file_menu.addAction("保存 (&S)")
        self._act_save.setShortcut("Ctrl+S")
        self._act_save.triggered.connect(self._save_image)
        self._act_save.setEnabled(False)

        self._act_saveas = file_menu.addAction("另存为... (&A)")
        self._act_saveas.setShortcut("Ctrl+Shift+S")
        self._act_saveas.triggered.connect(self._save_image_as)
        self._act_saveas.setEnabled(False)

        file_menu.addSeparator()

        self._recent_menu = file_menu.addMenu("最近文件 (&R)")
        self._update_recent_menu()

        file_menu.addSeparator()

        act_batch = file_menu.addAction("批量处理... (&B)")
        act_batch.triggered.connect(self._open_batch)

        file_menu.addSeparator()

        act_exit = file_menu.addAction("退出 (&Q)")
        act_exit.setShortcut("Ctrl+Q")
        act_exit.triggered.connect(self.close)

        # ---- 编辑 ----
        edit_menu = menubar.addMenu("编辑(&E)")
        self._act_undo = edit_menu.addAction("撤销 (&U)")
        self._act_undo.setShortcut("Ctrl+Z")
        self._act_undo.triggered.connect(self._undo)

        self._act_redo = edit_menu.addAction("重做 (&R)")
        self._act_redo.setShortcut("Ctrl+Shift+Z")
        self._act_redo.triggered.connect(self._redo)

        edit_menu.addSeparator()
        act_reset = edit_menu.addAction("重置到原始图像")
        act_reset.triggered.connect(self._reset_to_original)

        # ---- 视图 ----
        view_menu = menubar.addMenu("视图(&V)")
        act_zoom_in = view_menu.addAction("放大 (&I)")
        act_zoom_in.setShortcut("Ctrl++")
        act_zoom_in.triggered.connect(self._proc_view.zoom_in)

        act_zoom_out = view_menu.addAction("缩小 (&O)")
        act_zoom_out.setShortcut("Ctrl+-")
        act_zoom_out.triggered.connect(self._proc_view.zoom_out)

        act_fit = view_menu.addAction("适应窗口 (&F)")
        act_fit.setShortcut("Ctrl+0")
        act_fit.triggered.connect(self._proc_view.zoom_fit)

        act_actual = view_menu.addAction("实际大小 (100%)")
        act_actual.triggered.connect(self._proc_view.zoom_actual)

        view_menu.addSeparator()

        self._act_show_orig = view_menu.addAction("显示原图对比 (按住 Space)")
        self._act_show_orig.setCheckable(True)
        self._act_show_orig.setShortcut("Space")
        self._act_show_orig.triggered.connect(self._toggle_space)

        view_menu.addSeparator()

        self._act_histogram = view_menu.addAction("直方图面板")
        self._act_histogram.setCheckable(True)
        self._act_histogram.triggered.connect(self._toggle_histogram)

        # ---- 处理 ----
        proc_menu = menubar.addMenu("处理(&P)")
        self._add_action(proc_menu, "灰度化", self._apply_gray, "Ctrl+G")
        self._add_action(proc_menu, "直方图均衡化", self._apply_equalize, "Ctrl+E")
        self._add_action(proc_menu, "伽马校正...", self._apply_gamma)

        # ---- 滤波 ----
        filter_menu = menubar.addMenu("滤波(&L)")
        self._add_action(filter_menu, "均值滤波...", self._apply_blur_mean)
        self._add_action(filter_menu, "高斯滤波...", self._apply_blur_gaussian)
        self._add_action(filter_menu, "中值滤波...", self._apply_blur_median)
        self._add_action(filter_menu, "双边滤波...", self._apply_blur_bilateral)
        filter_menu.addSeparator()
        self._add_action(filter_menu, "自定义卷积核...", self._apply_custom_filter)

        # ---- 边缘检测 ----
        edge_menu = menubar.addMenu("边缘检测(&D)")
        self._add_action(edge_menu, "Sobel...", self._apply_sobel)
        self._add_action(edge_menu, "Canny...", self._apply_canny)
        self._add_action(edge_menu, "Laplacian...", self._apply_laplacian)
        self._add_action(edge_menu, "Roberts", self._apply_roberts)

        # ---- 形态学 ----
        morph_menu = menubar.addMenu("形态学(&M)")
        self._add_action(morph_menu, "腐蚀...", lambda: self._apply_morph("腐蚀"))
        self._add_action(morph_menu, "膨胀...", lambda: self._apply_morph("膨胀"))
        self._add_action(morph_menu, "开运算...", lambda: self._apply_morph("开运算"))
        self._add_action(morph_menu, "闭运算...", lambda: self._apply_morph("闭运算"))

        # ---- 特征 ----
        feature_menu = menubar.addMenu("特征(&F)")
        self._add_action(feature_menu, "Harris 角点...", self._apply_harris)
        self._add_action(feature_menu, "SIFT 特征", self._apply_sift)
        self._add_action(feature_menu, "ORB 特征...", self._apply_orb)

        # ---- 分割 ----
        seg_menu = menubar.addMenu("分割(&S)")
        self._add_action(seg_menu, "大津法阈值分割", self._apply_otsu)
        self._add_action(seg_menu, "分水岭算法", self._apply_watershed)

        # ---- 频域 ----
        freq_menu = menubar.addMenu("频域(&Q)")
        self._add_action(freq_menu, "FFT 分析", self._apply_fft_show)
        self._add_action(freq_menu, "FFT 滤波...", self._apply_fft_filter)
        self._add_action(freq_menu, "DCT 变换", self._apply_dct)

        # ---- Hough ----
        hough_menu = menubar.addMenu("Hough(&H)")
        self._add_action(hough_menu, "直线检测...", self._apply_hough_lines)
        self._add_action(hough_menu, "圆检测...", self._apply_hough_circles)

        # ---- 帮助 ----
        help_menu = menubar.addMenu("帮助")
        act_about = help_menu.addAction("关于 CV Toolbox")
        act_about.triggered.connect(self._show_about)

    @staticmethod
    def _add_action(menu: QMenu, text: str, slot, shortcut: str = None) -> QAction:
        act = menu.addAction(text)
        if shortcut:
            act.setShortcut(shortcut)
        act.triggered.connect(slot)
        return act

    # ==================================================================
    # 工具栏
    # ==================================================================

    def _create_toolbar(self):
        toolbar = QToolBar("主要工具")
        toolbar.setMovable(False)
        toolbar.setIconSize(toolbar.iconSize() * 1.2)
        self.addToolBar(toolbar)

        def _btn(text, tip, slot):
            act = toolbar.addAction(text)
            act.setToolTip(tip)
            act.triggered.connect(slot)
            return act

        _btn("📂 打开", "打开图像 (Ctrl+O)", self._open_image)
        _btn("💾 保存", "保存图像 (Ctrl+S)", self._save_image)
        toolbar.addSeparator()
        _btn("↩ 撤销", "撤销 (Ctrl+Z)", self._undo)
        _btn("↪ 重做", "重做 (Ctrl+Shift+Z)", self._redo)
        toolbar.addSeparator()
        _btn("◐ 灰度", "灰度化", self._apply_gray)
        _btn("◑ 均衡化", "直方图均衡化", self._apply_equalize)
        toolbar.addSeparator()
        _btn("🔍+", "放大 (Ctrl++)", self._proc_view.zoom_in)
        _btn("🔍-", "缩小 (Ctrl+-)", self._proc_view.zoom_out)
        _btn("⊞ 适应", "适应窗口 (Ctrl+0)", self._proc_view.zoom_fit)
        toolbar.addSeparator()
        act = _btn("⊙ 对比", "显示原图 (按住 Space)", self._toggle_space)
        act.setCheckable(True)
        self._act_show_orig_tb = act

    # ==================================================================
    # 快捷键
    # ==================================================================

    def _init_shortcuts(self):
        # 主要的快捷键已在菜单中注册，这里补一些额外的
        pass

    # ==================================================================
    # 文件操作
    # ==================================================================

    def _open_image(self):
        path = open_image_dialog(self)
        if not path:
            return
        self._load_image_file(path)

    def _load_image_file(self, path: str):
        """从文件路径加载图像"""
        try:
            # OpenCV BGR -> RGB
            bgr = cv2.imread(path)
            if bgr is None:
                show_error(self, "打开失败", f"无法读取图像:\n{path}")
                return
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self._processor.load_image(rgb)
            self._current_filepath = path
            self._add_recent_file(path)

            self._refresh_display()
            self._update_title()
            self._update_undo_redo()
            self._act_save.setEnabled(True)
            self._act_saveas.setEnabled(True)

            show_info(self, "图像已加载",
                      f"尺寸: {rgb.shape[1]} x {rgb.shape[0]}\n"
                      f"通道: {'灰度' if len(rgb.shape) == 2 else 'RGB'}")
        except Exception as e:
            show_error(self, "打开失败", str(e))

    def _save_image(self):
        if self._current_filepath:
            self._do_save(self._current_filepath)
        else:
            self._save_image_as()

    def _save_image_as(self):
        default_name = (os.path.basename(self._current_filepath)
                        if self._current_filepath else "output.png")
        path = save_image_dialog(self, "保存图像", default_name)
        if path:
            self._do_save(path)
            self._current_filepath = path
            self._update_title()

    def _do_save(self, path: str):
        try:
            img = self._processor.get_current_image()
            if img is None:
                show_warning(self, "保存失败", "没有可保存的图像")
                return
            # RGB -> BGR for OpenCV
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            success = cv2.imwrite(path, bgr)
            if success:
                show_info(self, "保存成功", f"已保存到:\n{path}")
            else:
                show_error(self, "保存失败", f"无法写入:\n{path}")
        except Exception as e:
            show_error(self, "保存失败", str(e))

    def _open_batch(self):
        dlg = BatchProcessorDialog(self)
        dlg.exec_()

    # ==================================================================
    # 撤销 / 重做 / 重置
    # ==================================================================

    def _undo(self):
        if not self._processor.can_undo():
            return
        img, name = self._processor.undo()
        self._refresh_display()
        self._update_undo_redo()
        self._status_bar.showMessage(f"撤销: {name}", 3000)

    def _redo(self):
        if not self._processor.can_redo():
            return
        img, name = self._processor.redo()
        self._refresh_display()
        self._update_undo_redo()
        self._status_bar.showMessage(f"重做: {name}", 3000)

    def _reset_to_original(self):
        img = self._processor.reset_to_original()
        if img is not None:
            self._refresh_display()
            self._update_undo_redo()
            self._status_bar.showMessage("已重置到原始图像", 3000)

    def _update_undo_redo(self):
        self._act_undo.setEnabled(self._processor.can_undo())
        self._act_redo.setEnabled(self._processor.can_redo())

    # ==================================================================
    # 处理操作
    # ==================================================================

    def _process_with_time(self, func, *args, **kwargs):
        """执行处理并计时"""
        if self._processing:
            return
        self._processing = True
        try:
            t0 = time.time()
            result = func(*args, **kwargs)
            elapsed = (time.time() - t0) * 1000
            if result is not None:
                self._refresh_display()
                self._update_undo_redo()
                self._time_label.setText(f"耗时: {elapsed:.0f} ms")
                name = self._processor.get_current_name()
                self._status_bar.showMessage(f"✓ {name}  ({elapsed:.0f} ms)", 5000)
        except Exception as e:
            show_error(self, "处理错误", str(e))
        finally:
            self._processing = False

    def _preview_callback(self, result: np.ndarray):
        """参数对话框的实时预览回调"""
        if result is not None:
            self._proc_view.set_image(result)
            self._update_proc_label()

    def _apply_gray(self):
        self._process_with_time(self._processor.apply_gray)

    def _apply_equalize(self):
        self._process_with_time(self._processor.apply_equalize_hist)
        # 更新直方图
        self._refresh_histogram()

    def _apply_gamma(self):
        img = self._processor.get_current_image()
        if img is None:
            return
        dlg = GammaDialog(self, img, self._preview_callback)
        if dlg.exec_() == QDialog.Accepted:
            result = dlg.get_result()
            if result is not None:
                self._processor.push_state("伽马校正", result)
                self._refresh_display()
                self._update_undo_redo()

    def _apply_blur_mean(self):
        self._process_with_time(self._processor.apply_blur_mean, 3)

    def _apply_blur_gaussian(self):
        self._process_with_time(self._processor.apply_blur_gaussian, 3, 1.0)

    def _apply_blur_median(self):
        self._process_with_time(self._processor.apply_blur_median, 3)

    def _apply_blur_bilateral(self):
        self._process_with_time(self._processor.apply_blur_bilateral, 9, 75, 75)

    def _apply_custom_filter(self):
        img = self._processor.get_current_image()
        if img is None:
            return
        from app.param_dialogs import CustomFilterDialog
        dlg = CustomFilterDialog(self, img, self._preview_callback)
        if dlg.exec_() == QDialog.Accepted:
            result = dlg.get_result()
            if result is not None:
                self._processor.push_state("自定义滤波", result)
                self._refresh_display()
                self._update_undo_redo()

    def _apply_sobel(self):
        from app.param_dialogs import SobelDialog
        img = self._processor.get_current_image()
        if img is None:
            return
        dlg = SobelDialog(self, img, self._preview_callback)
        if dlg.exec_() == QDialog.Accepted:
            result = dlg.get_result()
            if result is not None:
                self._processor.push_state(
                    f"Sobel(k={dlg._collect_params()['ksize']})", result)
                self._refresh_display()
                self._update_undo_redo()

    def _apply_canny(self):
        img = self._processor.get_current_image()
        if img is None:
            return
        from app.param_dialogs import CannyDialog
        dlg = CannyDialog(self, img, self._preview_callback)
        if dlg.exec_() == QDialog.Accepted:
            result = dlg.get_result()
            if result is not None:
                self._processor.push_state("Canny边缘检测", result)
                self._refresh_display()
                self._update_undo_redo()

    def _apply_laplacian(self):
        from app.param_dialogs import LaplacianDialog
        img = self._processor.get_current_image()
        if img is None:
            return
        dlg = LaplacianDialog(self, img, self._preview_callback)
        if dlg.exec_() == QDialog.Accepted:
            result = dlg.get_result()
            if result is not None:
                self._processor.push_state("Laplacian", result)
                self._refresh_display()
                self._update_undo_redo()

    def _apply_roberts(self):
        self._process_with_time(self._processor.apply_edge_roberts)

    def _apply_morph(self, op_name: str):
        img = self._processor.get_current_image()
        if img is None:
            return
        from app.param_dialogs import MorphDialog
        dlg = MorphDialog(self, img, op_name, self._preview_callback)
        if dlg.exec_() == QDialog.Accepted:
            result = dlg.get_result()
            if result is not None:
                self._processor.push_state(op_name, result)
                self._refresh_display()
                self._update_undo_redo()

    def _apply_harris(self):
        img = self._processor.get_current_image()
        if img is None:
            return
        from app.param_dialogs import HarrisDialog
        dlg = HarrisDialog(self, img, self._preview_callback)
        if dlg.exec_() == QDialog.Accepted:
            result = dlg.get_result()
            if result is not None:
                self._processor.push_state("Harris角点", result)
                self._refresh_display()
                self._update_undo_redo()

    def _apply_sift(self):
        self._process_with_time(self._processor.apply_feature_sift)

    def _apply_orb(self):
        img = self._processor.get_current_image()
        if img is None:
            return
        from app.param_dialogs import ORBDialog
        dlg = ORBDialog(self, img, self._preview_callback)
        if dlg.exec_() == QDialog.Accepted:
            result = dlg.get_result()
            if result is not None:
                self._processor.push_state("ORB特征", result)
                self._refresh_display()
                self._update_undo_redo()

    def _apply_otsu(self):
        self._process_with_time(self._processor.apply_threshold_otsu)

    def _apply_watershed(self):
        self._process_with_time(self._processor.apply_watershed)

    def _apply_fft_show(self):
        """FFT 分析：显示幅度谱"""
        img = self._processor.get_current_image()
        if img is None:
            return
        mag, phase, fft_data = self._processor.fft_analyze(img)
        # 将幅度谱转为 RGB 并推送
        mag_rgb = cv2.cvtColor(mag, cv2.COLOR_GRAY2RGB)
        self._processor.push_state("FFT幅度谱", mag_rgb)
        self._refresh_display()
        self._update_undo_redo()

    def _apply_fft_filter(self):
        img = self._processor.get_current_image()
        if img is None:
            return
        from app.param_dialogs import FFTFilterDialog
        dlg = FFTFilterDialog(self, img, self._preview_callback)
        if dlg.exec_() == QDialog.Accepted:
            result = dlg.get_result()
            if result is not None:
                self._processor.push_state("FFT滤波", result)
                self._refresh_display()
                self._update_undo_redo()

    def _apply_dct(self):
        self._process_with_time(self._processor.apply_dct)

    def _apply_hough_lines(self):
        img = self._processor.get_current_image()
        if img is None:
            return
        from app.param_dialogs import HoughLinesDialog
        dlg = HoughLinesDialog(self, img, self._preview_callback)
        if dlg.exec_() == QDialog.Accepted:
            result = dlg.get_result()
            if result is not None:
                self._processor.push_state("Hough直线", result)
                self._refresh_display()
                self._update_undo_redo()

    def _apply_hough_circles(self):
        img = self._processor.get_current_image()
        if img is None:
            return
        from app.param_dialogs import HoughCirclesDialog
        dlg = HoughCirclesDialog(self, img, self._preview_callback)
        if dlg.exec_() == QDialog.Accepted:
            result = dlg.get_result()
            if result is not None:
                self._processor.push_state("Hough圆", result)
                self._refresh_display()
                self._update_undo_redo()

    # ==================================================================
    # 显示更新
    # ==================================================================

    def _refresh_display(self):
        """刷新双面板显示"""
        orig = self._processor.get_original_image()
        proc = self._processor.get_current_image()
        if orig is not None:
            self._orig_view.set_image(orig)
            self._size_label.setText(
                f"尺寸: {orig.shape[1]}×{orig.shape[0]}")
        if proc is not None:
            self._proc_view.set_image(proc)
        self._update_labels()
        self._refresh_histogram()

    def _update_labels(self):
        """更新面板标题"""
        orig = self._processor.get_original_image()
        proc = self._processor.get_current_image()
        if orig is not None:
            ch = '灰度' if len(orig.shape) == 2 else 'RGB'
            self._orig_label.setText(
                f"原始图像  [{orig.shape[1]}×{orig.shape[0]} {ch}]")
        if proc is not None:
            ch = '灰度' if len(proc.shape) == 2 else 'RGB'
            name = self._processor.get_current_name()
            self._proc_label.setText(
                f"处理后图像  [{name}]  [{proc.shape[1]}×{proc.shape[0]} {ch}]")

    def _update_proc_label(self):
        """仅更新处理后标签（预览时用）"""
        proc = self._processor.get_current_image()
        if proc is not None:
            ch = '灰度' if len(proc.shape) == 2 else 'RGB'
            name = self._processor.get_current_name()
            self._proc_label.setText(
                f"处理后图像  [{name}]  [{proc.shape[1]}×{proc.shape[0]} {ch}]")

    def _refresh_histogram(self):
        """更新直方图"""
        if self._hist_dock.isVisible():
            orig = self._processor.get_original_image()
            proc = self._processor.get_current_image()
            self._hist_widget.set_image(orig, proc)

    def _update_title(self):
        title = "CV Toolbox - 计算机视觉工具箱"
        if self._current_filepath:
            title = f"{os.path.basename(self._current_filepath)} - {title}"
        self.setWindowTitle(title)

    # ==================================================================
    # 鼠标跟踪
    # ==================================================================

    def _on_mouse_moved(self, x: int, y: int, pixel):
        """鼠标在图像上移动时更新状态栏"""
        if pixel is None:
            self._pixel_label.setText("像素: ---")
            return
        if isinstance(pixel, np.ndarray):
            if len(pixel) == 3:
                r, g, b = pixel
                self._pixel_label.setText(
                    f"像素: ({x}, {y})  R={r} G={g} B={b}")
            elif len(pixel) == 1:
                self._pixel_label.setText(
                    f"像素: ({x}, {y})  {pixel[0]}")
        else:
            self._pixel_label.setText(
                f"像素: ({x}, {y})  {pixel}")

    # ==================================================================
    # 空间键对比
    # ==================================================================

    def _toggle_space(self):
        """切换原图对比模式"""
        self._space_pressed = not self._space_pressed
        self._update_space_view()
        self._act_show_orig_tb.setChecked(self._space_pressed)

    def _update_space_view(self):
        """Space 键按下/释放时切换显示"""
        if self._space_pressed:
            orig = self._processor.get_original_image()
            if orig is not None:
                self._proc_view.set_image(orig)
                self._proc_label.setText("原始图像 (对比模式)")
        else:
            self._refresh_display()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space and not self._space_pressed:
            self._space_pressed = True
            self._update_space_view()
            self._act_show_orig.setChecked(True)
            self._act_show_orig_tb.setChecked(True)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and self._space_pressed:
            self._space_pressed = False
            self._update_space_view()
            self._act_show_orig.setChecked(False)
            self._act_show_orig_tb.setChecked(False)
            event.accept()
            return
        super().keyReleaseEvent(event)

    # ==================================================================
    # 直方图面板
    # ==================================================================

    def _toggle_histogram(self):
        visible = not self._hist_dock.isVisible()
        self._hist_dock.setVisible(visible)
        self._act_histogram.setChecked(visible)
        if visible:
            self._refresh_histogram()

    # ==================================================================
    # 最近文件
    # ==================================================================

    def _add_recent_file(self, path: str):
        if path in self._recent_files:
            self._recent_files.remove(path)
        self._recent_files.insert(0, path)
        if len(self._recent_files) > self.RECENT_FILE_MAX:
            self._recent_files = self._recent_files[:self.RECENT_FILE_MAX]
        self._update_recent_menu()

    def _update_recent_menu(self):
        self._recent_menu.clear()
        if not self._recent_files:
            act = self._recent_menu.addAction("(无)")
            act.setEnabled(False)
            return
        for path in self._recent_files:
            name = os.path.basename(path)
            act = self._recent_menu.addAction(f"{name}  [{path}]")
            act.setData(path)
            act.triggered.connect(lambda checked, p=path: self._load_image_file(p))

    # ==================================================================
    # 关于
    # ==================================================================

    def _show_about(self):
        QMessageBox.about(self, "关于 CV Toolbox",
                          "<h2>CV Toolbox - 计算机视觉工具箱</h2>"
                          "<p>版本 1.0.0</p>"
                          "<p>基于 OpenCV + PyQt5 的综合图像处理桌面应用。</p>"
                          "<p>功能包括：</p>"
                          "<ul>"
                          "<li>图像基本处理（灰度化、直方图均衡化、伽马校正）</li>"
                          "<li>滤波（均值、高斯、中值、双边、自定义卷积核）</li>"
                          "<li>边缘检测（Sobel、Canny、Laplacian、Roberts）</li>"
                          "<li>形态学（腐蚀、膨胀、开运算、闭运算）</li>"
                          "<li>特征检测（Harris、SIFT、ORB）</li>"
                          "<li>图像分割（大津法、分水岭）</li>"
                          "<li>频域处理（FFT 分析/滤波、DCT）</li>"
                          "<li>Hough 变换（直线检测、圆检测）</li>"
                          "<li>批量处理</li>"
                          "</ul>")
