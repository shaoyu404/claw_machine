# tcp_adapter.py - Hardware communication module
# EPSON RC+ 7.0 遠端 Ethernet 協定

import socket
import logging
import time
import config

logger = logging.getLogger(__name__)

TERMINATOR = "\r\n"

# AI JSON 方向 → EPSON 軸向對應
DIRECTION_MAP = {
    "right":    "+X",
    "left":     "-X",
    "forward":  "+Y",
    "backward": "-Y",
    "up":       "+Z",
    "down":     "-Z",
    # 中文指令也支援
    "右":  "+X",
    "左":  "-X",
    "前":  "+Y",
    "後":  "-Y",
    "上":  "+Z",
    "下":  "-Z",
}


def build_commands(json_data: dict) -> list:
    """
    把 AI 輸出 JSON 轉成 EPSON RC+ 標準指令序列

    AI JSON 格式：
        {"direction": "left", "distance": 10, "action": "grab"}

    對應 EPSON 指令：
        $execute,"move here -X(10)"
        $execute,"Grip(1)"          ← 夾取指令（等對方確認後修改）
    """
    direction = json_data.get("direction", "")
    distance  = json_data.get("distance", 10)   # 單位：mm（等對方確認）
    action    = json_data.get("action", "")

    commands = []

    # 移動指令
    if direction:
        axis = DIRECTION_MAP.get(direction.lower(), direction)
        commands.append(f'$execute,"move here {axis}({distance})"')

    # 夾取 / 釋放指令 ⚠️ 等對方確認函數名稱
    if action in ("grab", "夾取", "抓"):
        commands.append('$execute,"Grip(1)"')
    elif action in ("release", "釋放", "放"):
        commands.append('$execute,"Grip(0)"')

    return commands


class TcpAdapter:
    """
    管理與 EPSON 機器手臂的 TCP 連線
    實作 EPSON RC+ 7.0 遠端 Ethernet 協定
    """

    def __init__(self, host: str = config.TCP_HOST, port: int = config.TCP_PORT):
        self.host = host
        self.port = port
        self.sock = None
        self.connected = False

    # ──────────────────────────────────────────
    #  連線管理
    # ──────────────────────────────────────────

    def connect(self) -> bool:
        """建立 TCP 連線並完成 EPSON Login 流程"""
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(config.TCP_TIMEOUT)
            self.sock.connect((self.host, self.port))
            logger.info(f"TCP 連線成功: {self.host}:{self.port}")

            # EPSON 連線後必須先 Login
            if not self._login():
                self.sock.close()
                self.sock = None
                return False

            self.connected = True
            return True

        except (socket.error, OSError) as e:
            logger.warning(f"無法連線至 {self.host}:{self.port}: {e}")
            self.connected = False
            return False

    def disconnect(self):
        """送出 Logout 並關閉連線"""
        if self.sock and self.connected:
            try:
                self._send_raw("$logout")
                logger.info("EPSON Logout 完成")
            except Exception:
                pass

        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

        self.connected = False
        logger.info("TCP 連線已關閉")

    def reconnect(self) -> bool:
        """斷線重連"""
        logger.info("嘗試重新連線...")
        self.disconnect()
        time.sleep(1)
        return self.connect()

    # ──────────────────────────────────────────
    #  EPSON 協定
    # ──────────────────────────────────────────

    def _send_raw(self, cmd: str) -> str:
        """
        送出一行 EPSON 指令，等待並回傳回應
        格式：$command\r\n → #command,result\r\n
        """
        full_cmd = cmd + TERMINATOR
        self.sock.sendall(full_cmd.encode('utf-8'))
        logger.debug(f"→ {cmd}")

        # 讀回應（直到 \r\n）
        response = b""
        self.sock.settimeout(config.TCP_TIMEOUT)
        while True:
            chunk = self.sock.recv(1024)
            if not chunk:
                break
            response += chunk
            if b"\r\n" in response:
                break

        resp_str = response.decode('utf-8').strip()
        logger.debug(f"← {resp_str}")
        return resp_str

    def _login(self) -> bool:
        """EPSON Login（不需要密碼）"""
        try:
            resp = self._send_raw("$login")
            if resp.startswith("#login,0"):
                logger.info("EPSON Login 成功")
                return True
            else:
                logger.error(f"EPSON Login 失敗: {resp}")
                return False
        except Exception as e:
            logger.error(f"Login 錯誤: {e}")
            return False

    def _check_response(self, resp: str) -> bool:
        """確認 EPSON 回應是否成功（以 #execute 開頭）"""
        return resp.startswith("#execute")

    def get_status(self) -> str:
        """取得控制器狀態"""
        if not self.connected:
            return "未連線"
        try:
            resp = self._send_raw("$getstatus")
            return resp
        except Exception as e:
            logger.error(f"GetStatus 錯誤: {e}")
            return f"錯誤: {e}"

    # ──────────────────────────────────────────
    #  指令傳送
    # ──────────────────────────────────────────

    def send(self, json_data: dict) -> bool:
        """
        送出 AI 解析後的 JSON 指令至機器手臂

        Args:
            json_data: AI 輸出的 JSON，格式：
                       {"direction": "left", "distance": 10, "action": "grab"}

        Returns:
            True 表示全部指令送出成功
        """
        if not self.connected:
            logger.warning("未連線，嘗試重連...")
            if not self.reconnect():
                return False

        commands = build_commands(json_data)
        if not commands:
            logger.warning(f"無法產生指令，JSON: {json_data}")
            return False

        logger.info(f"準備送出 {len(commands)} 條指令")

        try:
            for cmd in commands:
                resp = self._send_raw(cmd)
                logger.info(f"指令: {cmd} → 回應: {resp}")

                if not self._check_response(resp):
                    logger.error(f"指令執行失敗: {resp}")
                    return False

                time.sleep(0.05)  # 指令間隔，避免手臂來不及反應

            return True

        except (socket.error, OSError) as e:
            logger.error(f"傳送失敗: {e}")
            self.connected = False
            return False

    # ──────────────────────────────────────────
    #  Context Manager
    # ──────────────────────────────────────────

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
        return False