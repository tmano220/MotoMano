import sys
import select
import tty
import termios
import time
import numpy as np
from dynamixel_sdk import *

import robot_kinematics as kin

# --- 実機通信設定 ---
DEVICENAME            = '/dev/ttyUSB0'
BAUDRATE              = 1000000
PROTOCOL_VERSION      = 2.0

DXL_IDS               = [1, 2, 3]
ADDR_TORQUE_ENABLE    = 64
ADDR_GOAL_POSITION    = 116
ADDR_PRESENT_POSITION = 132

STEP_SIZE = 1.0  # 長押し移動用に調整 (1入力あたり 1.0 mm)

# ターミナルの非同期入力管理クラス
class KeyInput:
    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old_settings = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)  # エンターなしでキー入力を即時取得
        return self

    def __exit__(self, type, value, traceback):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    def get_key(self):
        """入力があれば1文字返し、無ければNoneを返す"""
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None

def main():
    portHandler = PortHandler(DEVICENAME)
    packetHandler = PacketHandler(PROTOCOL_VERSION)

    if not portHandler.openPort() or not portHandler.setBaudRate(BAUDRATE):
        print("通信ポートのセットアップに失敗しました")
        return

    # トルクON
    for dxl_id in DXL_IDS:
        packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, 1)

    # 初期位置取得とFK計算
    q_init = []
    for dxl_id in DXL_IDS:
        pos, _, _ = packetHandler.read4ByteTxRx(portHandler, dxl_id, ADDR_PRESENT_POSITION)
        q_init.append(pos)
    
    q_init_rad = kin.tick_to_rad(q_init)
    x_target = kin.forward_kinematics(q_init_rad)

    # 制御用パラメータ
    Kp = 4.0       # Pゲイン
    dt = 0.02      # 制御周期 50 Hz
    MAX_VEL = 80.0 # 最高手先速度制限 (mm/s)
    running = True

    print("\033[2J")  # 画面クリア

    try:
        with KeyInput() as key_in:
            while running:
                start_time = time.time()

                # --- 1. キーボード入力のチェック (ノンブロッキング) ---
                key = key_in.get_key()
                if key:
                    if key == 'x':
                        x_target[0] += STEP_SIZE
                    elif key == 'X':
                        x_target[0] -= STEP_SIZE
                    elif key == 'y':
                        x_target[1] += STEP_SIZE
                    elif key == 'Y':
                        x_target[1] -= STEP_SIZE
                    elif key == 'z':
                        x_target[2] += STEP_SIZE
                    elif key == 'Z':
                        x_target[2] -= STEP_SIZE
                    elif key == 'q':
                        running = False
                        break

                # --- 2. 現在状態の取得 ---
                q_curr = []
                for dxl_id in DXL_IDS:
                    pos, _, _ = packetHandler.read4ByteTxRx(portHandler, dxl_id, ADDR_PRESENT_POSITION)
                    q_curr.append(pos)
                q_curr_rad = kin.tick_to_rad(q_curr)
                x_curr = kin.forward_kinematics(q_curr_rad)
                q_deg = kin.rad_to_deg(q_curr_rad)

                # --- 3. 画面のリアルタイム上書き更新 (ANSI Escape Code) ---
                sys.stdout.write("\033[H")  # カーソルを画面左上に移動
                sys.stdout.write("========= 3-DOF Robot Arm Controller =========\n")
                sys.stdout.write(" [操作方法] (キーを押している間、連続移動します)\n")
                sys.stdout.write("  x / X (Shift+x) : X軸 移動 (+/-)\n")
                sys.stdout.write("  y / Y (Shift+y) : Y軸 移動 (+/-)\n")
                sys.stdout.write("  z / Z (Shift+z) : Z軸 移動 (+/-)\n")
                sys.stdout.write("  q               : 終了\n")
                sys.stdout.write("-----------------------------------------------\n")
                sys.stdout.write(f" 目標位置 [X, Y, Z] : [{x_target[0]:6.1f}, {x_target[1]:6.1f}, {x_target[2]:6.1f}] mm\n")
                sys.stdout.write(f" 現在位置 [X, Y, Z] : [{x_curr[0]:6.1f}, {x_curr[1]:6.1f}, {x_curr[2]:6.1f}] mm\n")
                sys.stdout.write(f" 関節角度 [S, L, U] : [{q_deg[0]:6.1f}°, {q_deg[1]:6.1f}°, {q_deg[2]:6.1f}°]\n")
                sys.stdout.write("===============================================\n")
                sys.stdout.flush()

                # --- 4. 分解速度法による位置制御 ---
                error = x_target - x_curr
                v_ref = Kp * error

                v_norm = np.linalg.norm(v_ref)
                if v_norm > MAX_VEL:
                    v_ref = (v_ref / v_norm) * MAX_VEL

                J = kin.get_jacobian(q_curr_rad)
                J_inv = np.linalg.pinv(J)
                q_dot = J_inv @ v_ref

                q_next_rad = q_curr_rad + q_dot * dt
                q_next_tick = kin.rad_to_tick(q_next_rad)

                for dxl_id, target_tick in zip(DXL_IDS, q_next_tick):
                    clamped_tick = int(np.clip(target_tick, 0, 4095))
                    packetHandler.write4ByteTxRx(portHandler, dxl_id, ADDR_GOAL_POSITION, clamped_tick)

                # 50Hz 周期保持
                elapsed = time.time() - start_time
                if elapsed < dt:
                    time.sleep(dt - elapsed)

    except KeyboardInterrupt:
        pass

    finally:
        print("\n\nトルクをオフにして安全に終了します...")
        for dxl_id in DXL_IDS:
            packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, 0)
        portHandler.closePort()

if __name__ == '__main__':
    main()