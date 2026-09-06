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
ADDR_OPERATING_MODE   = 11
ADDR_TORQUE_ENABLE    = 64
ADDR_GOAL_POSITION    = 116
ADDR_PRESENT_POSITION = 132

POSITION_CONTROL_MODE = 3  # 位置制御モード
STEP_SIZE = 2.0  # 1キー入力あたりの移動距離 (mm)

class KeyInput:
    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old_settings = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, type, value, traceback):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    def get_key(self):
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None

def main():
    portHandler = PortHandler(DEVICENAME)
    packetHandler = PacketHandler(PROTOCOL_VERSION)

    if not portHandler.openPort() or not portHandler.setBaudRate(BAUDRATE):
        print("通信ポートのセットアップに失敗しました")
        return

    # 位置制御モード(3)に切り替え
    for dxl_id in DXL_IDS:
        packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, 0)
        packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_OPERATING_MODE, POSITION_CONTROL_MODE)
        packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, 1)

    # 初期位置取得とFK計算
    q_init = []
    for dxl_id in DXL_IDS:
        pos, _, _ = packetHandler.read4ByteTxRx(portHandler, dxl_id, ADDR_PRESENT_POSITION)
        q_init.append(pos)
    
    q_curr_rad = kin.tick_to_rad(q_init)
    x_target = kin.forward_kinematics(q_curr_rad)

    # 制御用パラメータ
    Kp = 5.0       # Pゲイン
    dt = 0.02      # 制御周期 50 Hz (20ms)
    MAX_VEL = 60.0 # 最高手先速度制限 (mm/s)
    running = True

    print("\033[2J")  # 画面クリア

    try:
        with KeyInput() as key_in:
            while running:
                start_time = time.time()

                # 1. キーボード入力のチェック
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

                # 2. 現在状態の取得
                q_curr = []
                for dxl_id in DXL_IDS:
                    pos, _, _ = packetHandler.read4ByteTxRx(portHandler, dxl_id, ADDR_PRESENT_POSITION)
                    q_curr.append(pos)
                q_curr_rad = kin.tick_to_rad(q_curr)
                x_curr = kin.forward_kinematics(q_curr_rad)
                q_deg = kin.rad_to_deg(q_curr_rad)

                # 3. 画面描画
                sys.stdout.write("\033[H")
                sys.stdout.write("=== 3-DOF Robot Arm RMRC Controller ===\n")
                sys.stdout.write(" [操作方法] x/X: X軸 | y/Y: Y軸 | z/Z: Z軸 | q: 終了\n")
                sys.stdout.write("-----------------------------------------------\n")
                sys.stdout.write(f" 目標位置 [X, Y, Z] : [{x_target[0]:6.1f}, {x_target[1]:6.1f}, {x_target[2]:6.1f}] mm\n")
                sys.stdout.write(f" 現在位置 [X, Y, Z] : [{x_curr[0]:6.1f}, {x_curr[1]:6.1f}, {x_curr[2]:6.1f}] mm\n")
                sys.stdout.write(f" 関節角度 [S, L, U] : [{q_deg[0]:6.1f}°, {q_deg[1]:6.1f}°, {q_deg[2]:6.1f}°]\n")
                sys.stdout.write("===============================================\n")
                sys.stdout.flush()

                # 4. 分解速度法（RMRC）の計算
                error = x_target - x_curr
                v_ref = Kp * error

                v_norm = np.linalg.norm(v_ref)
                if v_norm > MAX_VEL:
                    v_ref = (v_ref / v_norm) * MAX_VEL

                J = kin.get_jacobian(q_curr_rad)
                J_inv = np.linalg.pinv(J)
                q_dot = J_inv @ v_ref  # 目標角速度 [rad/s]

                # 5. 角速度を積分して微小時間後の目標角度を計算 (q_next = q_curr + q_dot * dt)
                q_next_rad = q_curr_rad + q_dot * dt
                q_next_tick = kin.rad_to_tick(q_next_rad)

                # 6. 目標角度を Dynamixel へ送信
                for dxl_id, target_tick in zip(DXL_IDS, q_next_tick):
                    clamped_tick = int(np.clip(target_tick, 0, 4095))
                    packetHandler.write4ByteTxRx(portHandler, dxl_id, ADDR_GOAL_POSITION, clamped_tick)

                # 制御周期 (50Hz) 保持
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