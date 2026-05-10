"""CV Toolbox 应用入口

启动 PyQt5 应用，适应高 DPI 屏幕。
"""

import sys
import os

# 确保项目根目录在 sys.path 中（便于直接运行）
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

from app.main_window import MainWindow


def main():
    """应用入口函数"""
    # 高 DPI 支持
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setApplicationName("CV Toolbox")
    app.setOrganizationName("CVToolbox")

    # 全局字体
    font = QFont()
    font.setFamily("Segoe UI, Microsoft YaHei, sans-serif")
    font.setPointSize(10)
    app.setFont(font)

    # 全局样式
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
