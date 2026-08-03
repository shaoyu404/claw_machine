import socket
import time
import threading
import logging

# 設定 Logging 紀錄
logging.basicConfig(level=logging.INFO, format='[%(asctime)s][%(levelname)s] %(message)s')

class EpsonRemoteEthernet:
    def __init__(self, ip: str, port: int, password: str = "", heartbeat_interval: float = 2.0):
        self.ip = ip
        self.port = port
        self.password = password
        self.heartbeat_interval = heartbeat_interval
        
        self.sock = None
        self.is_connected = False
        self.is_logged_in = False
        
        # 執行緒安全鎖：確保一次只有一個指令在進行發送與接收，防止時序衝突
        self._lock = threading.Lock()
        
        # 心跳執行緒控制
        self._heartbeat_thread = None
        self._stop_heartbeat = threading.Event()
        
        # 機器人狀態快取
        self.latest_status = None

    def connect(self) -> bool:
        """建立 TCP Socket 連線"""
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(5.0)  # 設定通訊逾時時間
            self.sock.connect((self.ip, self.port))
            self.is_connected = True
            logging.info(f"成功連線至 Epson 機器人控制器 ({self.ip}:{self.port})")
            return True
        except Exception as e:
            logging.error(f"連線失敗: {e}")
            self.is_connected = False
            return False

    def disconnect(self):
        """關閉連線與停止心跳"""
        self.stop_heartbeat()
        if self.is_logged_in:
            self.logout()
            
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
        self.is_connected = False
        logging.info("已中斷與控制器的連線")

    def send_command(self, cmd: str) -> str:
        """
        核心指令發送函數 (具備執行緒鎖保護，確保時序安全)
        """
        if not self.is_connected:
            raise ConnectionError("尚未建立 TCP 連線，無法發送指令")

        # 使用 Lock 鎖定 Socket 存取，確保指令與回應成對，避免多執行緒競爭衝突
        with self._lock:
            try:
                # 指令格式必須以 CRLF (\r\n) 結尾
                full_cmd = f"${cmd}\r\n" if not cmd.startswith("$") else f"{cmd}\r\n"
                self.sock.sendall(full_cmd.encode('utf-8'))
                
                # 接收機器人控制器回應
                response = self.sock.recv(1024).decode('utf-8').strip()
                
                # 回應判斷：# 開頭為正常，! 開頭為錯誤
                if response.startswith("!"):
                    logging.warning(f"指令 [{cmd}] 執行回傳錯誤: {response}")
                else:
                    logging.debug(f"指令 [{cmd}] 回應: {response}")
                    
                return response
            except socket.timeout:
                logging.error(f"指令 [{cmd}] 通訊逾時！")
                return "!Timeout"
            except Exception as e:
                logging.error(f"發送指令 [{cmd}] 發生異常: {e}")
                self.is_connected = False
                return "!Exception"

    # ------------------------------------------------------------------
    # 常用 Epson 遠程指令封裝
    # ------------------------------------------------------------------
    def login(self) -> bool:
        """登入控制器"""
        cmd = f"login,{self.password}" if self.password else "login"
        res = self.send_command(cmd)
        if res.startswith("#login"):
            self.is_logged_in = True
            logging.info("登入成功！")
            return True
        logging.error("登入失敗")
        return False

    def logout(self) -> bool:
        """登出控制器"""
        res = self.send_command("logout")
        self.is_logged_in = False
        return res.startswith("#logout")

    def get_status(self) -> str:
        """取得控制器目前狀態 ($GetStatus)"""
        res = self.send_command("GetStatus")
        if res.startswith("#GetStatus") or res.startswith("#getstatus"):
            self.latest_status = res
        return res

    def start_function(self, func_no: int) -> bool:
        """執行指定編號的函數 (例如 $start,0 執行 Main0)"""
        res = self.send_command(f"start,{func_no}")
        return res.startswith("#start")

    def stop_all(self) -> bool:
        """停止所有任務及命令"""
        res = self.send_command("stop")
        return res.startswith("#stop")

    def set_motors_on(self, robot_no: int = 1) -> bool:
        """開啟機器人馬達"""
        res = self.send_command(f"SetMotorsOn,{robot_no}")
        return res.startswith("#SetMotorsOn") or res.startswith("#setmotorson")

    def set_motors_off(self, robot_no: int = 1) -> bool:
        """關閉機器人馬達"""
        res = self.send_command(f"SetMotorsOff,{robot_no}")
        return res.startswith("#SetMotorsOff") or res.startswith("#setmotorsoff")

    # ------------------------------------------------------------------
    # 心跳 (Heartbeat) 背景執行緒
    # ------------------------------------------------------------------
    def _heartbeat_loop(self):
        """心跳監測迴圈"""
        logging.info("啟動心跳 (Heartbeat) 監測背景作業...")
        while not self._stop_heartbeat.is_set():
            if self.is_connected and self.is_logged_in:
                status = self.get_status()
                if status.startswith("!"):
                    logging.warning("心跳檢查異常，控制器可能離線或報錯！")
            time.sleep(self.heartbeat_interval)
        logging.info("心跳監測已停止。")

    def start_heartbeat(self):
        """開啟心跳背景執行緒"""
        self._stop_heartbeat.clear()
        self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._heartbeat_thread.start()

    def stop_heartbeat(self):
        """停止心跳背景執行緒"""
        self._stop_heartbeat.set()
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=2.0)


# ======================================================================
# 使用範例 / 測試主程式
# ======================================================================
if __name__ == "__main__":
    # 請替換為實際機器人控制器的 IP 與 Port (手冊範例預設 Port 為 5000)
    ROBOT_IP = "127.0.0.1"
    ROBOT_PORT = 5000

    robot = EpsonRemoteEthernet(ip=ROBOT_IP, port=ROBOT_PORT, heartbeat_interval=1.5)

    try:
        # 1. 建立 TCP 連線
        if robot.connect():
            # 2. 發送登入指令
            if robot.login():
                # 3. 啟動背景心跳維護
                robot.start_heartbeat()

                # 4. 模擬主程式控制邏輯 (時序安全)
                logging.info("準備發送機器人控制指令...")
                
                # 啟動馬達
                robot.set_motors_on(robot_no=1)
                time.sleep(1)

                # 執行 Main0 函數 (對應 $start,0)
                logging.info("發送 $start,0 執行 Main0")
                robot.start_function(0)
                
                # 模擬主程式持續運行 5 秒，期間心跳背景會持續與 $start 競爭 Lock，但 Lock 會確保時序互不干擾
                time.sleep(5)

                # 停止任務
                logging.info("發送 $stop 停止任務")
                robot.stop_all()
                time.sleep(1)

                # 關閉馬達
                robot.set_motors_off(robot_no=1)

    except KeyboardInterrupt:
        logging.info("使用者中斷程式")
    finally:
        # 5. 安全斷開連線
        robot.disconnect()