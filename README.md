# CV Toolbox - 计算机视觉桌面工具箱

基于 OpenCV 和 PyQt5 的综合图像处理桌面应用，将数字图像处理课程中的算法落地为实际可用的工具。

## 功能概览

- **图像读写** — 支持 JPG/PNG/BMP/TIFF 等常见格式
- **基本处理** — 灰度化、直方图均衡化、伽马校正
- **滤波** — 均值滤波、高斯滤波、中值滤波、双边滤波、自定义卷积核
- **边缘检测** — Sobel、Canny、Laplacian、Roberts
- **形态学** — 腐蚀、膨胀、开运算、闭运算
- **特征检测** — Harris 角点、SIFT、ORB
- **图像分割** — 大津法（OTSU）阈值分割、分水岭算法
- **频域处理** — FFT 分析与滤波（低通/高通/带通）、DCT 变换
- **Hough 变换** — 直线检测、圆检测
- **批量处理** — 对文件夹内所有图片应用相同的处理流程

## 界面特征

- 双面板分割视图（原图 / 处理后），可拖动分割线
- 实时参数调节对话框（滑块 + 即时预览）
- 直方图面板（RGB 三通道 + 均衡化对比）
- 键盘快捷键（Ctrl+Z 撤销、Ctrl+S 保存、Space 原图对比等）
- 鼠标滚轮缩放、拖拽平移
- 状态栏显示像素 RGB 值、图像尺寸、处理耗时
- 处理历史可回退任意步骤
- 高 DPI 屏幕适配

## 截图

> TODO: 添加截图

## 安装

### 环境要求

- Python 3.8+
- Windows / macOS / Linux

### 步骤

```bash
# 1. 克隆或下载本项目
cd cv-toolbox

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行
python -m app.main
```

## 使用方法

### 基本流程

1. **打开图像** — 点击"文件 > 打开"或工具栏的打开按钮
2. **应用处理** — 从菜单栏选择所需的处理操作
3. **调整参数** — 在弹出的对话框中通过滑块调节参数，实时预览效果
4. **保存结果** — 点击"文件 > 保存"或"文件 > 另存为"
5. **批量处理** — 点击"文件 > 批量处理"，选择输入/输出文件夹和步骤

### 快捷键

| 快捷键 | 功能 |
|--------|------|
| Ctrl+O | 打开图像 |
| Ctrl+S | 保存图像 |
| Ctrl+Shift+S | 另存为 |
| Ctrl+Z | 撤销 |
| Ctrl+Shift+Z | 重做 |
| Ctrl+E | 直方图均衡化 |
| Ctrl+G | 灰度化 |
| Ctrl++ | 放大 |
| Ctrl+- | 缩小 |
| Ctrl+0 | 适应窗口 |
| Space (按住) | 显示原图对比 |
| Ctrl+Q | 退出 |

## 技术栈

| 组件 | 技术 |
|------|------|
| GUI 框架 | PyQt5 |
| 图像处理 | OpenCV (cv2) |
| 数值计算 | NumPy |
| 图表显示 | Matplotlib |
| 图像格式 | Pillow |
| 高级算法 | scikit-image |
| 打包工具 | PyInstaller |

## 项目结构

```
cv-toolbox/
├── app/
│   ├── __init__.py          # 包初始化
│   ├── main.py              # 应用入口
│   ├── main_window.py       # 主窗口（菜单、工具栏、双面板）
│   ├── image_processor.py   # 核心算法（所有图像处理函数）
│   ├── param_dialogs.py     # 参数调节对话框
│   ├── batch_processor.py   # 批量处理（多线程）
│   ├── histogram_widget.py  # 直方图显示组件
│   └── utils.py             # 辅助工具函数
├── examples/
│   └── README.md            # 示例说明
├── build.py                 # PyInstaller 打包脚本
├── requirements.txt         # Python 依赖
└── README.md
```

## 打包

```bash
pip install pyinstaller
python build.py
```

生成的可执行文件位于 `dist/CVToolbox.exe`。

## License

MIT License
