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
ADDR_GOAL_VELOCITY    = 104
ADDR_PRESENT_POSITION = 132

VELOCITY_CONTROL_MODE = 1
STEP_SIZE = 2  # 1キー入力あたりの移動距離 (mm)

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

    # 速度制御モードへ切り替え (トルクOFF状態で変更が必要)
    for dxl_id in DXL_IDS:
        packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, 0)
        packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_OPERATING_MODE, VELOCITY_CONTROL_MODE)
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

                # 1. キーボード入力のチェック
                key = key_in.get_key()
                if key:
                    if key == 'x':
                        x_target[0] += STEP_SIZE
                    elif key == 'c':
                        x_target[0] -= STEP_SIZE
                    elif key == 'y':
                        x_target[1] += STEP_SIZE
                    elif key == 'h':
                        x_target[1] -= STEP_SIZE
                    elif key == 'z':
                        x_target[2] += STEP_SIZE
                    elif key == 'a':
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
                sys.stdout.write("=== 3-DOF Robot Arm Velocity Controller ===\n")
                sys.stdout.write(" [操作方法] x/X: X軸 | y/Y: Y軸 | z/Z: Z軸 | q: 終了\n")
                sys.stdout.write("-----------------------------------------------\n")
                sys.stdout.write(f" 目標位置 [X, Y, Z] : [{x_target[0]:6.1f}, {x_target[1]:6.1f}, {x_target[2]:6.1f}] mm\n")
                sys.stdout.write(f" 現在位置 [X, Y, Z] : [{x_curr[0]:6.1f}, {x_curr[1]:6.1f}, {x_curr[2]:6.1f}] mm\n")
                sys.stdout.write(f" 関節角度 [S, L, U] : [{q_deg[0]:6.1f}°, {q_deg[1]:6.1f}°, {q_deg[2]:6.1f}°]\n")
                sys.stdout.write("===============================================\n")
                sys.stdout.flush()

                # 4. 分解速度法による目標角速度計算
                error = x_target - x_curr
                v_ref = Kp * error

                v_norm = np.linalg.norm(v_ref)
                if v_norm > MAX_VEL:
                    v_ref = (v_ref / v_norm) * MAX_VEL

                J = kin.get_jacobian(q_curr_rad)
                J_inv = np.linalg.pinv(J)
                q_dot = J_inv @ v_ref

                # 角度制限処理: 制限に達している状態でさらに外側へ向かう速度を0にする
                for i in range(len(q_dot)):
                    if q_curr_rad[i] <= kin.Q_MIN[i] and q_dot[i] < 0:
                        q_dot[i] = 0.0
                    elif q_curr_rad[i] >= kin.Q_MAX[i] and q_dot[i] > 0:
                        q_dot[i] = 0.0

                # 5. 角速度指令を Dynamixel へ送信
                q_dot_ticks = kin.rad_to_vel_tick(q_dot)

                for dxl_id, target_vel in zip(DXL_IDS, q_dot_ticks):
                    # 安全制限 (±1023: 約234 rpm)
                    clamped_vel = int(np.clip(target_vel, -1023, 1023))
                    packetHandler.write4ByteTxRx(portHandler, dxl_id, ADDR_GOAL_VELOCITY, clamped_vel & 0xFFFFFFFF)

                # 周期調整
                elapsed = time.time() - start_time
                if elapsed < dt:
                    time.sleep(dt - elapsed)

    except KeyboardInterrupt:
        pass

    finally:
        print("\n\nモータを停止してトルクをオフにします...")
        # 速度0を送信してからトルクOFF
        for dxl_id in DXL_IDS:
            packetHandler.write4ByteTxRx(portHandler, dxl_id, ADDR_GOAL_VELOCITY, 0)
            packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, 0)
        portHandler.closePort()

if __name__ == '__main__':
    main()