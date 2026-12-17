# AGENTS.md — 传送带控制 + Ubuntu 视觉上位机

## 0. 文档入口

- 产品功能和版本说明：`版本迭代说明.md`
- 传送带与视觉检测实现细节：`传送带与视觉检测技术文档.md`
- MQTT 协议和终端调试命令：`通讯协议.txt`
- 主控、相机和机器人总流程：`总体流程说明.txt`
- 当前代码主目录：`py/`
- ESP32-S3 参考固件：`11/`
- RDK X5 模型归档：`models/`

`通讯协议.txt` 是通信格式的权威手稿。代码、文档或测试出现冲突时，优先核对该文件和当前 `py/core/mqtt_client.py`。

## 1. 工作区结构

```text
11/                         ESP32-S3 PlatformIO/Arduino 参考固件
py/                         Python PyQt6 上位机
  core/                     配置、MQTT、ROS 相机启动
  ui/                       主窗口、页面和控件
  vision/                   相机、Worker、YOLO、扫码、标定、模型
  config/                   JSON 配置和样本图片
  main_controller.py        独立 MQTT 主控状态机
  models/ 不在 py 下        根目录 models/ 保存模型转换包
通讯协议.txt                 MQTT 协议手稿
版本迭代说明.md               产品说明
传送带与视觉检测技术文档.md     技术实现文档
```

## 2. `11/` — ESP32-S3 固件参考

### 2.1 构建和烧录

```bash
cd 11
pio run
pio run -t upload
pio run -e esp32s3-ota -t upload
pio device monitor
```

- 默认串口监视波特率：115200。
- OTA 烧录前必须把 `platformio.ini` 的 `upload_port` 改成板子实际 IP。
- 板子有 OTG 和 TTL 两个 USB 口；当前 `platformio.ini` 未启用 USB CDC，`Serial` 输出走 TTL 口。

### 2.2 主要引脚

| GPIO | 功能 |
|---|---|
| 4 | 按钮，内部上拉，按下为 LOW |
| 7 | 电位器 ADC |
| 18 / 15 | 传送带电机 A / B |
| 5 | 光纤传感器，NPN，LOW 表示检测到物体 |
| 16 / 17 | STS3215 舵机串口 RX / TX，1 Mbps |
| 48 | 板载 NeoPixel |

舵机速度寄存器 46：`0` 停止，`1~13` 反转，`128~141` 正转。

### 2.3 当前协议要求

`11/src` 仍是历史参考实现，包含旧命令名和旧 Broker 地址。现场接入前必须按 `通讯协议.txt` 对齐：

- `ht/cmd/1`：`belt stop`、`belt auto`、`tt fwd`、`tt rev`、`tt stop`、`speed 0~100`。
- `ht/status/1`：`{"belt":0,"tt":0,"speed":0,"sensor":0}`。
- `ht/avail/1`：`online/offline`，使用遗嘱和 retain。
- 不要把旧 `dj`、`speed 0~13` 协议当成当前正式协议。

## 3. `py/` — Python 上位机

### 3.1 运行

```bash
cd py
./run.sh
```

手动运行：

```bash
cd py
source /opt/ros/humble/setup.bash
source .venv/bin/activate
python3 main.py
```

`main.py` 启动 PyQt6、启动 HP60C ROS2 相机节点，并在退出时关闭相机节点。

### 3.2 依赖

Python 依赖见 `py/requirements.txt`：

- PyQt6
- paho-mqtt
- opencv-python
- numpy
- ultralytics / torch
- pyzbar
- Pillow
- qtawesome

ROS2 依赖见 `py/ros-requirements.txt`：

- ROS2 Humble
- `rclpy`
- `sensor_msgs`
- `cv_bridge`
- `image_transport`

HP60C 驱动需要单独编译到 ROS2 工作区。

### 3.3 页面和应用架构

当前有三个主页面：

1. **产线控制中心**：`py/ui/pages/conveyor_page.py`
   - MQTT 连接入口。
   - 传送带、转盘控制。
   - 按站号 0～3 排列主控、传送带、相机、机器人状态卡片，在线状态和 CMD/STATUS 日志。
   - `ht/cmd/1`、`ht/status/1`、`ht/cmd/2`、`ht/status/2` 日志。
2. **相机界面**：`py/ui/pages/production_page.py`
   - C1～C4 预览和检测/扫码控制。
   - 模型、槽位参数、检测区域。
   - 颜色标定、二值化标定、双相机标定。
   - 配置包导入/导出。
3. **订单信息**：`py/ui/pages/order_page.py`
   - 显示 `ht/status/0` 的订单状态流水。
   - 保存颜色、规格、码值、库位和统计。

`py/ui/pages/camera_page.py` 已删除，不要重新引入旧的单摄页面。

独立主控程序是 `py/main_controller.py`，桌面快捷方式通过
`py/run_main_controller.sh` 在终端启动。它编排传送带、C1、C2、机器人和订单号。

### 3.4 核心模块

- `py/core/mqtt_shared.py`：全局 MQTT 单例和 Broker 信息。
- `py/core/mqtt_client.py`：paho-mqtt 网络线程、消息分发、任务结果发布。
- `py/core/config.py`：JSON 配置单例。
- `py/core/config_bundle.py`：配置 ZIP 导出、校验、原子导入。
- `py/main_controller.py`：站0 独立主控状态机和订单号持久化。
- `py/vision/production_manager.py`：模型、相机槽位、Worker、任务状态和 MQTT 任务调度。
- `py/vision/worker.py`：普通 RGB 相机读帧、YOLO、扫码。
- `py/vision/depth_worker.py`：HP60C ROS2 RGB/深度、深度值、HSV、二值化精测。
- `py/vision/detector.py`：Ultralytics/BPU 统一推理接口。
- `py/vision/bpu_model.py`：RDK X5 BPU 前处理、raw 解码和 NMS。
- `py/vision/qr_decoder.py`：渐进式二维码/条形码搜索。
- `py/vision/color_samples.py`：颜色样本、HSV 区间、面积/深度规格。
- `py/vision/binary_calibration.py`：二值化 include/exclude 范围和掩膜。
- `py/vision/dual_calibration.py`：C1→C2 Homography 标定数据层。

## 4. MQTT 通信

### 4.1 主题

| 主题 | 方向 | 用途 |
|---|---|---|
| `ht/cmd/1` | 上位机 → 传送带控制板 | 传送带、转盘、速度 |
| `ht/status/1` | 控制板 → 上位机 | 传送带状态 JSON |
| `ht/avail/1` | 控制板 → Broker | `online/offline` |
| `ht/cmd/2` | 主控 → 上位机 | 视觉任务 JSON |
| `ht/status/2` | 上位机 → 主控 | 视觉回执、检测和扫码结果 |
| `ht/cmd/0` | 上位机 → 独立主控 | `run <速度>` / `stop` |
| `ht/status/0` | 独立主控 → 上位机 | 订单过程、检测整合、入库结果 |
| `ht/avail/0` | 独立主控 → Broker | `online/offline` |
| `ht/cmd/3` | 独立主控 → 机器人 | `go g1...g10` / `stop` |
| `ht/status/3` | 机器人 → 独立主控 | `done` |
| `ht/avail/3` | 机器人 → Broker | `online/offline` |

### 4.2 连接行为

- `py/main.py` 和 `py/run.sh` 不负责启动 mosquitto；Broker 服务由系统服务、容器或外部设备提供。
- Broker 默认 `127.0.0.1:1883`，匿名。
- 传送带页面的“连接设备”建立全局连接。
- 不自动重连；断开后由用户重新连接。
- 命令不使用 retain。
- 状态和存活使用 QoS1 + retain。
- MQTT 回调运行在网络线程，UI 更新必须通过 Qt 信号。
- 启动横幅中的设备 IPv4 是启动时快照，网卡地址变化后不会自动刷新终端输出。
- Broker 进程是唯一的；如果 Broker 监听 `0.0.0.0:1883`，不同网段客户端使用各自可达的网卡 IPv4，不保证都使用同一个地址。

### 4.3 视觉任务规则

正式指令使用 JSON：

```json
{"EN":"1","task_id":"T0001","camera_id":"c1"}
```

停止：

```json
{"EN":"0","task_id":"T0001","camera_id":"c1"}
```

- `c1` 固定执行 YOLO。
- `c2`、`c3`、`c4` 固定执行扫码。
- 同一时间只执行一个视觉任务。
- `task_id` 由主控生成，同一物料流程沿用。
- 任务状态只使用“任务执行中”“任务完成”“空闲”。
- 扫码无内置最大扫描时间，由主控发送停止指令结束。
- MQTT 不设置扫码 ROI；C2 的产线 ROI 由 C1 检测框经双相机标定映射生成。

## 5. 相机槽位

- C1：HP60C 深度相机，RGB + uint16 深度图，深度单位为毫米。
- C2：普通 RGB 相机，扫码，并接收 C1→C2 映射 ROI。
- C3、C4：普通 RGB 相机，扫码。
- 所有槽位共享模型单例，避免重复加载。
- 同一时间只允许一个视觉任务，启动任务时可释放其他槽位资源。
- 相机无任务空闲 10 分钟后关闭槽位设备。

## 6. 深度检测流程

C1 深度模式的数据链路：

```text
ROS2 RGB + depth
  → YOLO AABB
  → 框内 HSV 中位数
  → 框内二值化
  → 最大轮廓 / minAreaRect
  → 旋转精测框 + px_area + angle
  → 深度值
  → 颜色分类 + 规格分类
```

- RGB 话题：`/ascamera_hp60c/camera_publisher/rgb0/image`
- 深度话题：`/ascamera_hp60c/camera_publisher/depth0/image_raw`
- 深度格式：`uint16`，单位 mm，0 表示无效。
- RGB/深度分辨率不一致时，检测框坐标按比例转换到深度图。
- 不要因为深度中心盲区而只读单个中心像素；必要时使用有效像素统计。

## 7. 颜色、规格和二值化

### 7.1 颜色

- 颜色特征使用 YOLO 框内 HSV 中位数。
- H 范围为 0～179，支持跨 0 环绕区间。
- HSV 区间命中优先；未设置区间的颜色使用样本最近邻兼容。
- 检测列表中的 HSV 显示当前框的中位数。

### 7.2 规格

- `area`：旋转精测框面积，单位 `px²`。
- `depth`：深度值，单位 `mm`。
- 每个颜色、每个规格独立配置闭区间。
- 当前判断依据保存在 `color_samples.json` 的 `spec_metric`。

### 7.3 二值化

- `include` 范围输出前景 1，`exclude` 范围优先输出 0。
- 支持矩形样本、样本截图、黑白过滤、`connect_gap_px`。
- 没有 include 范围时可回退 Otsu。
- 二值化只服务精测和预览，不改变 YOLO、深度或扫码算法。

## 8. 双相机标定

- C1 为源相机，C2 为目标相机。
- 使用 `cv2.findHomography(..., cv2.RANSAC)` 计算平面映射。
- 双相机只保存一套对应点、正反映射矩阵和误差，不按物料规格复制。
- 物料规格名称直接复用颜色标定中的大小规格，不由双相机页面新建。
- 至少 4 组不共线点，建议 9～16 组以上。
- 保存正向和逆向 Homography、RANSAC 内外点和重投影误差。
- 只有 RMS 误差和有效点数量都合格才算标定成功。
- C1 检测框四角映射到 C2，生成外扩后的扫码 ROI。
- 手动默认 ROI 和自动映射 ROI 分开保存。
- 映射失败必须清空本次映射结果，不能复用上一次 ROI。

## 9. 扫码

- 使用 `pyzbar/ZBar`，由 `DecodeThread` 独立解码。
- v1.2 渐进式搜索默认时间片约 600 ms。
- 搜索状态跨帧保存，支持搜索游标、帧指纹门和 quick-skip。
- ROI 解码失败后可回退整帧搜索。
- 扫码成功后自动停止本轮扫码，结果框冻结显示。
- 不要在没有用户要求时修改扫码算法或删除测试结论。

## 10. 配置和模型

### 10.1 配置文件

- `py/config/production_config.json`：模型、槽位、ROI、BPU 类别名。
- `py/config/camera_config.json`：窗口和通用配置。
- `py/config/color_samples.json`：颜色、样本、HSV、规格。
- `py/config/binary_calibration.json`：二值化范围。
- `py/config/dual_camera_calibration.json`：一套双相机对应点和矩阵。
- `py/config/robot_point_calibration.json`：一套像素→机器人标定和各规格物块高度。
- `py/config/main_controller_state.json`：主控订单号。
- `py/config/order_history.json`：订单状态流水。
- 样本图片分别位于 `color_samples/imgs/` 和 `binary_samples/imgs/`。

### 10.2 配置包

- 配置包是 ZIP，包含 `py/config/` 全部配置和样本图片。
- 使用 `manifest.json` 和 SHA-256 校验。
- 导入时检查路径穿越、符号链接、文件清单和哈希。
- 导入使用临时目录和原子替换。
- 目标机器不存在的绝对模型路径会自动清空，导入后需要重新选模型。

### 10.3 模型

- `.pt`：Ultralytics YOLO，本机训练/调试。
- `.bin`：RDK X5 BPU，生产推理。
- 当前归档：`models/yolo11n_fang_rdk_x5_20261203/`。
- 当前板端 `model.bin` 已于 2026-12-04 使用 `max` 校准重新转换，用于降低 RDK X5 原始框的右下位置偏差。
- 当前模型：YOLO11n、640×640、Batch 1、FP32、无动态轴、无 Simplify、无 NMS。
- BPU 运行端当前类别名：`bpu_names: ["f"]`。
- raw 输出由 `vision/bpu_model.py` 解码并执行 NMS；不要套用 YOLOv10 的 NMS-free 流程。

## 11. 修改约束

- 先读 `通讯协议.txt`、本文档和技术文档，再改代码。
- 不要大规模重构现有页面、相机生命周期、Worker 或 MQTT 任务状态机。
- 不要修改 YOLO 模型、模型类别和推理流程，除非用户明确要求。
- 不要破坏相机预览、HP60C ROS2、颜色识别、二值化、深度处理、扫码或 MQTT。
- 双相机标定和颜色/二值化标定保持模块独立。
- 不要把 MQTT 动态 ROI 加回来。
- 不要把旧文本视觉指令当成正式协议。
- 修改配置结构时保留旧配置迁移逻辑。
- 测试脚本和临时考卷用完即删；长期能力放在正式程序中。
- 不要提交 `.pyc`、`__pycache__`、临时模型转换目录或测试输出。

## 12. 测试和回归

至少回归：

1. 传送带命令、状态推送和 `ht/avail/1`。
2. C1 预览、YOLO、深度值、HSV、旋转框。
3. C2～C4 扫码和扫码结果框。
4. 颜色样本、HSV 跨 0 红色、面积/深度规格。
5. 二值化 include/exclude、黑白过滤和断裂连接。
6. C1→C2 点映射、框映射、反向映射和误差。
7. 手动 ROI 与映射 ROI 互不覆盖。
8. MQTT 启动、停止、忙碌和完成回执。
9. 配置包导出、导入和模型路径清理。
10. 主控启动/停止、传感器停带、C1/C2 超时和四面扫码。
11. A0/A1/B0/B1/g10 入库映射、订单号递增和订单状态流水。

## 13. 跨设备部署

- 本机 Broker 和上位机通常运行在同一台 Ubuntu 机器，默认 `127.0.0.1`。
- 跨设备时使用运行 mosquitto/Broker 的主机上与客户端同网段或路由可达的 IPv4，不要直接使用启动横幅里的任意一个当前设备 IPv4；端口 1883，匿名连接。
- 多网卡部署时确认 mosquitto 监听 `0.0.0.0:1883` 或对应网卡地址；客户端应连接其所在网段可达的 Broker IP。
- 地瓜派部署项目路径通常为 `/home/sunrise/Desktop/RDK11_03/chuan-song-dai`。
- 推送代码到硬件设备前先做 Python 语法编译和必要的离屏/板端冒烟测试。
- 外部设备写入、删除和 SSH 操作需要单独确认权限。
