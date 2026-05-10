#!/usr/bin/env python3
"""PyInstaller 打包脚本 — 生成 Windows 独立可执行文件。

用法：
    python build.py

依赖：
    pip install pyinstaller
"""

import os
import shutil
import sys

# 确保在项目根目录运行
_project_root = os.path.abspath(os.path.dirname(__file__))
os.chdir(_project_root)

# 清理旧构建
for d in ["build", "dist"]:
    shutil.rmtree(d, ignore_errors=True)

import PyInstaller.__main__

PyInstaller.__main__.run([
    "app/main.py",
    "--name=CVToolbox",
    "--onefile",
    "--windowed",
    "--clean",
    "--noconfirm",
    "--add-data=app;app",  # 确保 app 包被包含
    "--hidden-import=PyQt5.sip",
    "--hidden-import=cv2",
    "--hidden-import=numpy",
    "--hidden-import=matplotlib",
    "--hidden-import=matplotlib.backends.backend_qt5agg",
    "--hidden-import=PIL",
    "--hidden-import=skimage",
    "--icon=NONE",  # 暂不设图标；可将 .ico 文件放入项目后用 --icon=icon.ico
])

print("\n打包完成！可执行文件位于: dist/CVToolbox.exe")
