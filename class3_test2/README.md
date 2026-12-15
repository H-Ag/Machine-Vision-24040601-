# Class 3 - 练习 2：3 通道彩色图像直方图均衡

- `class3_test2/main.cpp`：主函数源码文件（解决方案为 `class3_test2.slnx`）
- `lena.png`：用于 3 通道彩色均衡测试的 Lena 原图（来自之前实验摆正结果）
- `output/1_eq_bgr.png`：BGR 三通道拆分分别做 equalizeHist 后合并的结果图
- `output/2_eq_hsv.png`：转换到 HSV 空间仅均衡亮度 V 通道的结果图（色彩更自然）
- `output/3_compare.png`：原图 / BGR 均衡 / HSV-V 均衡三联对比图
- `output/4_v_hist.png`：V 通道直方图对比曲线图（灰=原图，橙=BGR均衡，绿=HSV均衡）
