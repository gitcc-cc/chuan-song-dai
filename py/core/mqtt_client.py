"""
mqtt_client.py - 主控 MQTT 通信封装库

本文件封装了与 主控 通过 MQTT 协议通信的所有功能。

主要职责：
1. 连接/断开 MQTT Broker（消息代理服务器）
2. 订阅指定主题，接收 主控 发来的状态消息
3. 向 主控 发送控制命令（传送带、舵机等）
4. 支持产线控制模式的双向通信（命令 + 检测结果）
5. 提供线程安全的状态管理

使用场景：
- 传送带控制页面：连接 broker，发送电机控制命令，接收状态反馈
- 产线控制页面：接收产线指令，发送检测结果

依赖：
- paho-mqtt: MQTT 客户端库
- json: 消息序列化/反序列化
- threading: 多线程同步

作者：自动生成
日期：2026-09-22
"""

import paho.mqtt.client as mqtt
import json
import threading
import time
from collections import deque


class MqttClient:
    """
    主控 MQTT 通信客户端类

    该类封装了与主控通信的所有 MQTT 操作。
    支持两种工作模式：
    1. 传送带控制模式（topic_cmd/topic_sta）：发送电机命令，接收状态
    2. 产线控制模式（topic_cmd2/topic_sta2）：接收产线指令，发送检测结果

    属性：
        broker (str): MQTT 服务器地址
        port (int): MQTT 服务器端口，默认 1883
        connected (bool): 当前连接状态，True 表示已连接
    """

    def __init__(self, broker='127.0.0.1', port=1883):
        """
        初始化 主控 客户端实例

        参数：
            broker (str): MQTT 服务器地址，默认 '127.0.0.1'（本机）
            port (int): MQTT 服务器端口，默认 1883（MQTT 标准端口）

        说明：
            初始化时会创建 MQTT 客户端对象，设置回调函数，
            但不会立即连接服务器，需要调用 connect() 方法。
        """
        # 保存连接参数
        self.broker = broker
        self.port = port

        # MQTT 主题配置（topic 是消息的"地址"，类似频道号）
        # cmd = command（命令），sta = status（状态）
        self.topic_cmd = 'ht/cmd/1'      # 传送带控制命令：GUI → 主控
        self.topic_sta = 'ht/status/1'   # 传送带状态：主控 → GUI
        self.topic_cmd2 = 'ht/cmd/2'     # 产线控制指令：主控 → GUI
        self.topic_sta2 = 'ht/status/2'  # 产线检测结果：GUI → 主控
        self.topic_main_cmd = 'ht/cmd/0'      # 上位机 → 独立主控程序
        self.topic_main_status = 'ht/status/0'  # 独立主控 → 上位机订单状态
        self.topic_robot_cmd = 'ht/cmd/3'      # 主控 → 机器人
        self.topic_robot_status = 'ht/status/3'  # 机器人 → 主控
        self.topic_avail = 'ht/avail/+'  # 设备存活（通配符订阅；每设备一条 ht/avail/<id>）
        self._avail_prefix = 'ht/avail/'

        # 缓存 主控 最后一次发送的状态（JSON 格式）
        self._last_status = None

        # 线程锁：保证多线程环境下读写 _last_status 的安全
        # 为什么需要锁？因为 MQTT 回调和主线程可能同时访问 _last_status
        self._lock = threading.Lock()

        # 产线指令回调函数：当收到产线指令时调用
        # 回调函数签名：callback(payload_str)
        self._prod_cmd_callback = None
        self._main_status_callback = None

        # 状态推送回调：主控状态一变就主动发 topic_sta，收到即回调
        # 回调函数签名：callback(status_dict)，MQTT 网络线程中调用
        self._status_callback = None

        # 消息日志回调：每收到一条消息（任意订阅话题）就回调，供界面日志行显示
        # 回调函数签名：callback(topic, payload_str)，MQTT 网络线程中调用
        self._msg_log_callback = None
        self._tx_log_callback = None
        self._recent_tx = deque(maxlen=32)

        # 设备存活状态 {设备号: "online"/"offline"}（retain + 遗嘱机制，见 _on_message）
        self._avail = {}
        # 存活状态回调：callback(device_id, state)，MQTT 网络线程中调用
        self._avail_callback = None

        # 创建 MQTT 客户端对象
        # VERSION2 表示使用 paho-mqtt 2.x 版本的回调 API
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

        # 绑定三个核心回调函数
        self.client.on_connect = self._on_connect      # 连接成功时触发
        self.client.on_disconnect = self._on_disconnect  # 连接断开时触发
        self.client.on_message = self._on_message        # 收到消息时触发

        # 连接状态标志，初始为未连接
        self.connected = False

        # 线程事件对象：用于同步等待连接结果
        # 调用 event.set() 会唤醒所有等待的线程
        # 调用 event.wait(timeout) 会阻塞等待，直到被唤醒或超时
        self._event = threading.Event()

    def connect(self, timeout=5):
        """
        连接到 MQTT Broker（消息代理服务器）

        参数：
            timeout (int): 连接超时时间（秒），默认 5 秒

        返回：
            bool: True 表示连接成功，False 表示连接失败或超时

        工作流程：
        1. 停止之前的网络循环（如果有的话）
        2. 重置连接状态
        3. 设置重连延迟（0-1秒随机）
        4. 尝试连接服务器
        5. 启动网络循环线程
        6. 等待连接成功或超时

        注意：
            - 该方法会阻塞当前线程，直到连接成功或超时
            - 连接失败后需要手动再次调用 connect() 重试
        """
        try:
            # 停止之前的网络循环线程（防止重复启动）
            self.client.loop_stop()

            # 重置同步事件，准备等待新的连接结果
            self._event.clear()

            # 重置连接状态为未连接
            self.connected = False

            # 设置重连延迟：min_delay=0, max_delay=1 秒
            # 这样如果连接失败，重试间隔会是 0-1 秒的随机值
            self.client.reconnect_delay_set(0, 1)

            # 打印连接信息，方便调试
            print(f"[MQTT] 正在连接 {self.broker}:{self.port} ...")

            # 调用 paho-mqtt 的 connect 方法
            # 参数 60 是 keepalive 时间（秒），超过这个时间没有通信会认为连接断开
            self.client.connect(self.broker, self.port, 60)

            # 启动网络循环线程（在后台运行，处理所有 MQTT 通信）
            # loop_start() 会创建一个守护线程，自动处理消息收发
            self.client.loop_start()

            # 等待连接结果：最多等待 timeout 秒
            # _event.wait() 会阻塞，直到 _on_connect 中调用 _event.set()
            result = self._event.wait(timeout=timeout)

            if result:
                # 连接成功（_on_connect 回调已被触发）
                print(f"[MQTT] 连接成功: {self.broker}:{self.port}")
            else:
                # 连接超时：超过 timeout 秒仍未收到连接确认
                print(f"[MQTT] 连接超时 ({timeout}s): {self.broker}:{self.port}")
                # 超时后停止网络循环，避免资源浪费
                self.client.loop_stop()

            return result

        except Exception as e:
            # 捕获所有异常（如网络错误、服务器不可达等）
            print(f"[MQTT] 连接异常: {e}")
            return False

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        """
        MQTT 连接成功回调函数（由 paho-mqtt 在连接成功后自动调用）

        参数：
            client: MQTT 客户端实例
            userdata: 用户自定义数据（本例未使用）
            flags: 连接标志
            reason_code: 连接结果码，reason_code.is_failure 为 False 表示成功
            properties: 连接属性

        动作：
        1. 标记连接状态为已连接
        2. 唤醒等待连接的线程（connect() 方法中的 _event.wait()）
        3. 订阅需要监听的主题
        """
        # 检查连接是否成功（reason_code 为 0 表示成功）
        if not reason_code.is_failure:
            # 标记连接成功
            self.connected = True

            # 唤醒所有等待的线程（主要是 connect() 方法）
            self._event.set()

            # 订阅主题：只有订阅了某个主题，才能收到该主题的消息
            # topic_sta: 传送带状态（主控 → GUI），QoS1 配合主控的 retain 快照
            # topic_cmd2: 产线控制指令（主控 → GUI）
            # ht/avail/+: 所有设备存活状态（retain，重订阅即收到各设备当前值）
            client.subscribe(self.topic_sta, qos=1)
            client.subscribe(self.topic_cmd2)
            client.subscribe(self.topic_avail, qos=1)
            client.subscribe(self.topic_cmd)
            client.subscribe(self.topic_sta2, qos=1)
            client.subscribe(self.topic_main_status, qos=1)
            client.subscribe(self.topic_robot_cmd)
            client.subscribe(self.topic_robot_status, qos=1)

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties):
        """
        MQTT 连接断开回调函数（由 paho-mqtt 在连接断开后自动调用）

        参数：
            client: MQTT 客户端实例
            userdata: 用户自定义数据
            disconnect_flags: 断开标志
            reason_code: 断开原因码
            properties: 连接属性

        动作：
            标记连接状态为未连接

        注意：
            本例没有实现自动重连，断开后需要手动调用 connect() 重连
        """
        # 标记连接已断开
        self.connected = False

    def _on_message(self, client, userdata, msg):
        """
        收到 MQTT 消息时的回调函数（由 paho-mqtt 在收到消息后自动调用）

        参数：
            client: MQTT 客户端实例
            userdata: 用户自定义数据
            msg: 消息对象，包含：
                - msg.topic: 消息主题（从哪个频道收到的）
                - msg.payload: 消息内容（字节数组）

        处理逻辑：
        1. 如果是传送带状态消息 → 解析 JSON 并缓存
        2. 如果是产线控制指令 → 调用注册的回调函数

        注意：
            该函数在 MQTT 网络线程中执行，不是主线程！
            所以回调中不要做耗时操作，否则会影响其他消息处理
        """
        # 根据消息主题分发处理
        payload = msg.payload.decode(errors="replace")
        # 通用消息日志：CMD/STATUS/存活主题全部记录；自己的发布只记发送方向。
        if self._msg_log_callback and not self._consume_own_tx(msg.topic, payload):
            try:
                self._msg_log_callback(msg.topic, payload)
            except Exception as e:
                print(f"[MQTT] 消息日志回调错误: {e}")

        if msg.topic == self.topic_sta:
            # 传送带状态：主控状态一变就主动推（push），无问自答
            try:
                data = json.loads(msg.payload.decode())
                # 使用线程锁保护 _last_status 的读写
                with self._lock:
                    # 缓存最后状态（供 send('status') 等待方对比用）
                    # 例如：{"belt": 0, "tt": 1, "speed": 45, "sensor": 0}
                    self._last_status = data
                # 推送即回调，交给上层显示（MQTT 网络线程，勿在回调里碰 UI）
                if self._status_callback:
                    try:
                        self._status_callback(data)
                    except Exception as e:
                        print(f"[MQTT] 状态回调错误: {e}")
            except:
                # JSON 解析失败时静默忽略（可能收到空消息或格式错误）
                pass

        elif msg.topic.startswith(self._avail_prefix):
            # 设备存活状态：ht/avail/<设备号> = "online"/"offline"
            # 由设备上线时主动发（birth）、掉线时 broker 按遗嘱发（LWT），均 retain
            device_id = msg.topic[len(self._avail_prefix):]
            state = msg.payload.decode().strip().lower()
            with self._lock:
                self._avail[device_id] = state
            if self._avail_callback:
                try:
                    self._avail_callback(device_id, state)
                except Exception as e:
                    # 回调函数执行出错，打印错误信息
                    print(f"[MQTT] 存活回调错误: {e}")

        elif msg.topic == self.topic_cmd2:
            # 处理产线控制指令
            # 正式指令格式为 JSON（EN/task_id/camera_id；EN=0 停止）。
            payload = msg.payload.decode().strip()

            # 如果设置了回调函数，就调用它
            if self._prod_cmd_callback:
                try:
                    self._prod_cmd_callback(payload)
                except Exception as e:
                    # 回调函数执行出错，打印错误信息
                    print(f"[MQTT] 产线指令处理错误: {e}")

        elif msg.topic == self.topic_main_status:
            payload = msg.payload.decode(errors="replace").strip()
            try:
                data = json.loads(payload)
            except (TypeError, ValueError):
                data = {"status": payload}
            if self._main_status_callback:
                try:
                    self._main_status_callback(data)
                except Exception as e:
                    print(f"[MQTT] 主控状态回调错误: {e}")

    def disconnect(self):
        """
        断开与 MQTT Broker 的连接

        参数：无
        返回：无

        工作流程：
        1. 标记连接状态为未连接
        2. 重置同步事件
        3. 停止网络循环线程
        4. 断开与服务器的连接

        注意：
            调用此方法后，如果需要重新通信，必须再次调用 connect()
        """
        # 标记连接已断开
        self.connected = False

        # 重置同步事件
        self._event.clear()

        try:
            # 停止网络循环线程（停止在后台收发消息）
            self.client.loop_stop()

            # 如果当前确实连接着，才发送断开请求
            if self.client.is_connected():
                self.client.disconnect()
        except:
            # 忽略任何断开时的异常（如网络已经断开）
            pass

    def send(self, cmd, timeout=3):
        """
        向 主控 发送控制命令

        参数：
            cmd (str): 要发送的命令字符串
            timeout (int): 等待响应的超时时间（秒），仅对 'status' 命令有效

        返回：
            str: 命令执行结果
                - 'ok': 普通命令发送成功（无响应）
                - JSON 字符串: 'status' 命令的返回值
                - None: 发送失败（未连接或超时）

        支持的命令：
            - 'status': 查询状态（GUI 已改 push 即显，此命令仅手动兜底）
            - 'belt stop': 传送带停止
            - 'belt auto': 传送带自动（传感器联动）
            - 'tt fwd': 转盘正转
            - 'tt rev': 转盘反转
            - 'tt stop': 转盘停止
            - 'speed N': 转盘速度（0-100，百分比）

        注意：
            - 发送前会检查连接状态，未连接则直接返回 None
            - 只有 'status' 命令会等待响应，其他命令发送后直接返回 'ok'
        """
        # 检查是否已连接，未连接则无法发送
        if not self.connected:
            return None

        # 发布消息到传送带控制主题
        # publish() 是非阻塞的，消息会在后台发送
        self.client.publish(self.topic_cmd, cmd)
        self._emit_tx_log(self.topic_cmd, cmd)

        # 如果是查询状态的命令，需要等待 主控 回复
        if cmd == 'status':
            # 记录发送前的状态快照，用于检测是否收到新状态
            old = self._last_status

            # 计算超时截止时间
            deadline = time.time() + timeout

            # 循环等待，直到收到新状态或超时
            while time.time() < deadline:
                with self._lock:
                    # 检查状态是否已更新（且不为 None）
                    if self._last_status and self._last_status != old:
                        # 收到新状态，返回 JSON 字符串
                        return json.dumps(self._last_status)

                # 短暂休眠，避免 CPU 空转
                # 100 毫秒的间隔足够响应 MQTT 通信
                time.sleep(0.1)

        # 普通命令（非 status）直接返回 'ok'
        # 或者 status 命令超时后也返回 'ok'
        return "ok"

    def is_connected(self):
        """
        检查当前连接状态

        参数：无
        返回：
            bool: True 表示已连接且连接有效，False 表示未连接或连接已断开

        说明：
            同时检查 self.connected 标志和底层 client 的连接状态
            这样更可靠，因为 client 的状态可能在后台发生变化
        """
        # 两个条件都满足才认为真正连接
        return self.connected and self.client.is_connected()

    def set_prod_cmd_callback(self, callback):
        """
        设置产线指令回调函数

        参数：
            callback (callable): 回调函数，签名如下：
                def callback(payload_str: str) -> None
            - payload_str: 主控发来的正式 JSON 指令字符串。

        返回：无

        说明：
            当收到 主控 发来的产线控制指令时，会调用此回调函数。
        正式协议使用 JSON：EN/task_id/camera_id；EN=0 停止任务。
        MQTT 不设置扫码 ROI，也不再支持旧文本指令。

        使用示例：
            def handle_cmd(payload):
                print(f"收到指令: {payload}")

            client.set_prod_cmd_callback(handle_cmd)
        """
        self._prod_cmd_callback = callback

    def set_avail_callback(self, callback):
        """
        设置设备存活状态回调函数

        参数：
            callback (callable): 回调函数，签名如下：
                def callback(device_id: str, state: str) -> None
                - device_id: 设备号（"1"=传送带板、"2"=主控...）
                - state: "online" 或 "offline"

        返回：无

        说明：
            订阅的是通配符 ht/avail/+，所有设备各用一条 ht/avail/<id> 存活话题。
            retain + 遗嘱机制：上线发 online、掉线由 broker 替发 offline。
            注意：此回调在 MQTT 网络线程中执行，更新界面必须经 Qt 信号转发。
        """
        self._avail_callback = callback

    def set_status_callback(self, callback):
        """
        设置状态推送回调函数（主控变化即发，收到即回调）

        参数：
            callback (callable): 回调函数，签名如下：
                def callback(data: dict) -> None
                - data: 状态字典，如 {"belt": 0, "tt": 1, "speed": 45, "sensor": 0}

        返回：无

        说明：
            每收到一条 topic_sta 状态消息就调用一次（含 retain 补发的快照）。
            注意：此回调在 MQTT 网络线程中执行，更新界面必须经 Qt 信号转发。
        """
        self._status_callback = callback

    def set_main_status_callback(self, callback):
        """设置站0主控状态回调，供订单信息页更新任务进度。"""
        self._main_status_callback = callback

    def set_msg_log_callback(self, callback):
        """
        设置通用消息日志回调（每条收到的消息都回调一次）

        参数：
            callback (callable): 回调函数，签名如下：
                def callback(topic: str, payload: str) -> None
                - topic: 消息主题，如 "ht/status/1"、"ht/avail/1"
                - payload: 消息内容（文本）

        返回：无

        说明：
            ht/cmd/1、ht/status/1、ht/cmd/2、ht/status/2、ht/avail/+ 的消息
            都会进来。注意在 MQTT 网络线程中执行。
        """
        self._msg_log_callback = callback

    def set_tx_log_callback(self, callback):
        """设置发送消息日志回调，用于界面显示 ht/cmd/1 和 ht/status/2。"""
        self._tx_log_callback = callback

    def _emit_tx_log(self, topic, payload):
        with self._lock:
            self._recent_tx.append((topic, payload, time.monotonic()))
        if not self._tx_log_callback:
            return
        try:
            self._tx_log_callback(topic, payload)
        except Exception as exc:
            print(f"[MQTT] 发送日志回调错误: {exc}")

    def _consume_own_tx(self, topic, payload):
        """吞掉本客户端发布消息的 Broker 回显，避免发送日志重复。"""
        now = time.monotonic()
        with self._lock:
            for index, (tx_topic, tx_payload, stamp) in enumerate(self._recent_tx):
                if tx_topic == topic and tx_payload == payload and now - stamp < 2.0:
                    del self._recent_tx[index]
                    return True
        return False

    def get_avail(self, device_id: str):
        """
        查询设备存活状态（本地缓存，来源于 retain 消息）

        参数：
            device_id (str): 设备号，如 "1"

        返回：
            str: "online" / "offline"
            None: 从未收到过该设备的存活消息
        """
        with self._lock:
            return self._avail.get(device_id)

    def send_prod_status(self, status):
        """发送产线任务 JSON 回执到 ht/status/2，使用 QoS1 + retain。"""
        if not self.is_connected():
            return False
        payload = status if isinstance(status, str) else json.dumps(
            status, ensure_ascii=False)
        self.client.publish(
            self.topic_sta2,
            payload,
            qos=1,
            retain=True,
        )
        self._emit_tx_log(self.topic_sta2, payload)
        return True

    def send_main_command(self, command: str, speed: int = None):
        """发送站0主控启动/停止命令；启动时附带 GUI 当前速度。"""
        if not self.is_connected():
            return False
        text = str(command or "").strip().lower()
        if text not in ("run", "stop"):
            return False
        payload = f"run {int(speed)}" if text == "run" and speed is not None else text
        self.client.publish(
            self.topic_main_cmd,
            payload,
            qos=1,
            retain=False,
        )
        self._emit_tx_log(self.topic_main_cmd, payload)
        return True

    def send_prod_result(self, slot_id: int, detections: list):
        """
        发送产线检测结果到 主控

        参数：
            slot_id (int): 槽位编号（1、2、3 或 4）
            detections (list): 检测结果列表，格式为 [
                {
                    "class": "类别名称",
                    "confidence": 置信度,
                    "depth": 深度值（毫米）或 null
                },
                ...
            ]

        返回：无

        说明：
            检测结果会以 JSON 格式发送到 topic_sta2 主题，
            主控 收到后会根据结果控制舵机分拣。

        注意：
            - 未连接时直接返回，不发送
            - ensure_ascii=False 确保中文字符正常传输
        """
        # 未连接时无法发送
        status = {
            "slot_id": slot_id,
            "detections": detections
        }
        self.send_prod_status(status)
