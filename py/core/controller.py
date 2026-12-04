"""
业务逻辑层
==========
负责所有业务判断和数据处理，包括：
- 传送带/转盘状态映射（数字 → 文字）
- 传感器状态判断
- 速度值校验和限制

这一层不关心界面怎么显示，也不关心数据怎么传输。
修改业务规则时，只需要改这个文件。
"""


class Controller:
    """
    业务控制器
    集中管理所有状态映射和业务判断逻辑。
    MainWindow 遇到"该怎么判断"的问题时，问 Controller。
    """

    # ============ 传送带状态映射表 ============
    # 传送带控制板返回的数字 → (显示文字, 颜色)
    # 传送带只有两个动作：停止 / 自动（传感器联动）
    BELT_MAP = {
        0: ("停止", "#999999"),
        1: ("自动", "#FFC300"),
    }

    # ============ 转盘状态映射表 ============
    # 转盘：停止 / 正转 / 反转
    TT_MAP = {
        0: ("停止", "#999999"),
        1: ("正转", "#07C160"),
        2: ("反转", "#576B95"),
    }

    # ============ 速度范围限制 ============
    # 转盘速度以百分比表示：0~100（%）
    SPEED_MIN = 0
    SPEED_MAX = 100

    def get_belt_text(self, state):
        """
        根据传送带状态数字，返回显示文字和颜色

        参数:
            state: 传送带状态数字 (0=停止, 1=自动)

        返回:
            (文字, 颜色) 的元组，例如 ("自动", "#FFC300")
            未知状态返回 ("未知", "#ffffff")
        """
        return self.BELT_MAP.get(state, ("未知", "#ffffff"))

    def get_tt_text(self, state):
        """
        根据转盘状态数字，返回显示文字和颜色

        参数:
            state: 转盘状态数字 (0=停止, 1=正转, 2=反转)

        返回:
            (文字, 颜色) 的元组，例如 ("正转", "#07C160")
            未知状态返回 ("未知", "#ffffff")
        """
        return self.TT_MAP.get(state, ("未知", "#ffffff"))

    def get_sensor_text(self, sensor):
        """
        根据传感器数字，返回显示文字和颜色

        参数:
            sensor: 传感器值 (0 = 检测到, 非0 = 未检测)

        返回:
            (文字, 颜色) 的元组
        """
        if sensor == 0:
            return ("检测到！", "#fa5151")
        else:
            return ("未检测", "#909399")

    def clamp_speed(self, value):
        """
        将速度值限制在合法范围内 (0~100，百分比)

        参数:
            value: 用户输入的速度值

        返回:
            限制后的整数值
        """
        return max(self.SPEED_MIN, min(self.SPEED_MAX, int(value)))

    def get_speed_command(self, speed_value):
        """
        根据速度值，生成设置速度的命令

        参数:
            speed_value: 速度值 0~100（百分比，已校验）

        返回:
            要发送的命令字符串，例如 "speed 45"
        """
        return f"speed {speed_value}"