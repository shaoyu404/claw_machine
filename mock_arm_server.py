# mock_arm_server.py - Mock EPSON RC+ TCP Server
# 模擬 EPSON RC+ 7.0 遠端 Ethernet 協定，供測試用

import socket
import threading
import time
import logging
import re

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("mock_arm")

# 模擬手臂狀態
arm_state = {
    "position": {"X": 0, "Y": 0, "Z": 0},
    "grip": 0,       # 0=釋放, 1=夾取
    "running": False,
}


def parse_move_command(cmd_str: str):
    """
    解析 move here 指令
    例：move here +X(10) → axis=+X, distance=10
        move here -Z(5)  → axis=-Z, distance=5
    """
    match = re.search(r'move\s+here\s+([+-][XYZ])\((\d+(?:\.\d+)?)\)', cmd_str, re.IGNORECASE)
    if match:
        axis     = match.group(1).upper()
        distance = float(match.group(2))
        return axis, distance
    return None, None


def parse_grip_command(cmd_str: str):
    """
    解析 Grip 指令
    例：Grip(1) → 1,  Grip(0) → 0
    """
    match = re.search(r'Grip\((\d)\)', cmd_str, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def handle_command(raw_cmd: str) -> str:
    """
    處理單一 EPSON 指令，回傳對應回應字串

    EPSON 協定：
      送出  $login                       → 回傳  #login,0
      送出  $getstatus                   → 回傳  #getstatus,00110000001,0501
      送出  $start,0                     → 回傳  #start,0
      送出  $execute,"move here +X(10)"  → 回傳  #execute,"move here +X(10)"
      送出  $execute,"Grip(1)"           → 回傳  #execute,"Grip(1)"
      送出  $logout                      → 回傳  #logout,0
    """
    cmd = raw_cmd.strip()
    logger.info(f"→ 收到: {cmd}")

    # $login
    if cmd.lower() == "$login":
        logger.info("  [LOGIN] 登入成功")
        return "#login,0"

    # $logout
    if cmd.lower() == "$logout":
        logger.info("  [LOGOUT] 登出")
        return "#logout,0"

    # $getstatus
    if cmd.lower() == "$getstatus":
        # 00110000001 = 狀態位元, 0501 = 版本
        return "#getstatus,00110000001,0501"

    # $start,0
    if cmd.lower().startswith("$start"):
        arm_state["running"] = True
        logger.info("  [START] 手臂啟動")
        return "#start,0"

    # $stop
    if cmd.lower() == "$stop":
        arm_state["running"] = False
        logger.info("  [STOP] 手臂停止")
        return "#stop,0"

    # $execute,"..."
    if cmd.lower().startswith("$execute,"):
        # 取出引號內的命令字串
        inner_match = re.match(r'\$execute,[""]?(.+?)[""]?\s*$', cmd, re.IGNORECASE)
        if not inner_match:
            logger.warning(f"  [EXECUTE] 格式錯誤: {cmd}")
            return "#execute,error"

        inner = inner_match.group(1).strip().strip('"').strip('"').strip('"')

        # ── move here ──
        axis, distance = parse_move_command(inner)
        if axis:
            direction_char = axis[0]   # + 或 -
            axis_char      = axis[1]   # X / Y / Z

            before = arm_state["position"][axis_char]
            if direction_char == "+":
                arm_state["position"][axis_char] += distance
            else:
                arm_state["position"][axis_char] -= distance
            after = arm_state["position"][axis_char]

            # 模擬移動時間（distance * 0.01 秒，最多 2 秒）
            move_time = min(distance * 0.01, 2.0)
            time.sleep(move_time)

            print(f"\n{'='*50}")
            print(f"  🦾 MOVE COMMAND")
            print(f"{'='*50}")
            print(f"  軸向:    {axis}")
            print(f"  距離:    {distance} mm")
            print(f"  位置:    {axis_char}: {before} → {after}")
            print(f"  所有軸: X={arm_state['position']['X']}, "
                  f"Y={arm_state['position']['Y']}, "
                  f"Z={arm_state['position']['Z']}")
            print(f"{'='*50}\n")
            logger.info(f"  [MOVE] {axis}({distance}) | 位置更新: {arm_state['position']}")
            return f'#execute,"{inner}"'

        # ── Grip ──
        grip_val = parse_grip_command(inner)
        if grip_val is not None:
            arm_state["grip"] = grip_val
            action_str = "夾取 🤏" if grip_val == 1 else "釋放 ✋"
            time.sleep(0.3)  # 模擬夾爪動作時間

            print(f"\n{'='*50}")
            print(f"  🦾 GRIP COMMAND")
            print(f"{'='*50}")
            print(f"  動作:  {action_str}")
            print(f"  狀態:  {'CLOSED' if grip_val == 1 else 'OPEN'}")
            print(f"{'='*50}\n")
            logger.info(f"  [GRIP] {action_str}")
            return f'#execute,"{inner}"'

        # 其他 execute（例如 print）
        logger.info(f"  [EXECUTE] 通用指令: {inner}")
        time.sleep(0.1)
        return f'#execute,"{inner}"'

    # 未知指令
    logger.warning(f"  [UNKNOWN] 不認識的指令: {cmd}")
    return "#error,unknown_command"


def handle_client(conn, addr):
    """處理單一 client 連線"""
    logger.info(f"Client 連線: {addr}")
    buffer = b""

    try:
        while True:
            chunk = conn.recv(1024)
            if not chunk:
                break
            buffer += chunk

            # EPSON 用 \r\n 作為指令結尾，可能一次收到多行
            while b"\r\n" in buffer:
                line, buffer = buffer.split(b"\r\n", 1)
                raw_cmd = line.decode('utf-8').strip()
                if not raw_cmd:
                    continue

                response = handle_command(raw_cmd)
                logger.info(f"← 回傳: {response}")
                conn.sendall((response + "\r\n").encode('utf-8'))

    except (socket.error, OSError) as e:
        logger.warning(f"Client {addr} 連線中斷: {e}")
    finally:
        conn.close()
        logger.info(f"Client {addr} 已斷線")


def start_server(host="127.0.0.1", port=9999):
    """啟動 Mock EPSON 手臂 server"""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(5)

    logger.info("=" * 50)
    logger.info("  🦾 MOCK EPSON ARM SERVER")
    logger.info(f"  監聽 {host}:{port}")
    logger.info("  模擬 EPSON RC+ 7.0 遠端 Ethernet 協定")
    logger.info("=" * 50)

    print(f"\n  🦾 Mock Arm Server 啟動！")
    print(f"  📍 {host}:{port}")
    print(f"  📋 支援指令：")
    print(f'     $login / $logout')
    print(f'     $getstatus')
    print(f'     $start,0 / $stop')
    print(f'     $execute,"move here +X(10)"')
    print(f'     $execute,"Grip(1)" / $execute,"Grip(0)"')
    print(f"  📝 Ctrl+C 停止\n")

    try:
        while True:
            conn, addr = server.accept()
            thread = threading.Thread(target=handle_client, args=(conn, addr), daemon=True)
            thread.start()
    except KeyboardInterrupt:
        print("\n  關閉 Mock Arm Server...")
    finally:
        server.close()


if __name__ == "__main__":
    start_server()