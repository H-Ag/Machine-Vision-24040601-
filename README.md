# 机器视觉作业说明

- `00_所有主代码&输出图片结果速览/`：**作业汇总文件夹**，每题目录内直接放了 `main.cpp` 和按序号命名的输出结果图，方便直接查阅：
  - `class1_test1`：连通域标记（对应工程 `test1_connected`）
  - `class1_test2`：硬币计数与标记（对应工程 `test2_coins`）
  - `class1_test3`：圆孔检测（对应工程 `test3_kong`）
  - `class2_test1`：轮廓识别、长边识别与五条直线标注（对应工程 `class2_test1`）
  - `class2_test2`：倾斜图像摆正（对应工程 `class2_test2`）
  - `class2_test3`：书本透视摆正（对应工程 `class2_test3`）

- 其余文件夹（`test1_connected`、`test2_coins`、`test3_kong`、`class2_test1`、`class2_test2`、`class2_test3`）均为对应的**完整 Visual Studio + OpenCV 工程文件夹**，如需重新编译运行可直接打开各自目录下的 `Hello_opencv.slnx`。
- 每个工程文件夹下的运行输出图片统一存放在各自的 `output` 文件夹中（`class2_test1`~`class2_test3` 位于 `<工程目录>/output/`，`test1_connected`、`test2_coins`、`test3_kong` 位于 `<工程目录>/Hello_opencv/output/`）。
