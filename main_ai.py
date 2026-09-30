import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")

import threading
import time
from dynamixel_sdk import *
import numpy as np

from llm_generator import generate_trajectory_function
import robot_kinematics as kin

# --- 実機通信設定 ---
DEVICENAME = "/dev/ttyUSB0"
BAUDRATE = 1000000
PROTOCOL_VERSION = 2.0
DXL_IDS = [1, 2, 3]
ADDR_OPERATING_MODE = 11
ADDR_TORQUE_ENABLE = 64
ADDR_GOAL_VELOCITY = 104
ADDR_PRESENT_POSITION = 132
VELOCITY_CONTROL_MODE = 1

current_trajectory = None
trajectory_start_time = 0.0
running = True


def default_hold_trajectory(init_pos):
    return lambda t: init_pos


def safe_input(prompt_text):
    """端末のロケールに影響されない安全な入力読み込み"""
    sys.stdout.write(prompt_text)
    sys.stdout.flush()
    line_bytes = sys.stdin.buffer.readline()
    return line_bytes.decode("utf-8", errors="replace").strip()


def input_thread_func():
    global current_trajectory, trajectory_start_time, running
    print(
        "\n[AI Trajectory Ready] 指示を入力してください (例: '場を明るくして', '元気に手を振って', 'q'で終了):"
    )

    while running:
        user_input = safe_input("\n>> ")
        if user_input.lower() == "q":
            running = False
            break

        if not user_input:
            continue

        print("🤖 LLMで軌道を生成中...")
        try:
            current_trajectory = generate_trajectory_function(user_input)
            trajectory_start_time = time.time()
            print("✨ 軌道生成完了！動作を実行します。")
        except Exception as e:
            print(f"❌ 軌道生成エラー: {e}")


def main():
    global current_trajectory, trajectory_start_time, running

    portHandler = PortHandler(DEVICENAME)
    packetHandler = PacketHandler(PROTOCOL_VERSION)

    if not portHandler.openPort() or not portHandler.setBaudRate(BAUDRATE):
        print("通信ポートのセットアップに失敗しました")
        return

    # モータ初期化
    for dxl_id in DXL_IDS:
        packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, 0)
        packetHandler.write1ByteTxRx(
            portHandler, dxl_id, ADDR_OPERATING_MODE, VELOCITY_CONTROL_MODE
        )
        packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, 1)

    # 初期位置取得
    q_init = []
    for dxl_id in DXL_IDS:
        pos, _, _ = packetHandler.read4ByteTxRx(
            portHandler, dxl_id, ADDR_PRESENT_POSITION
        )
        q_init.append(pos)

    q_init_rad = kin.tick_to_rad(q_init)
    x_init = kin.forward_kinematics(q_init_rad)

    current_trajectory = default_hold_trajectory(x_init)
    trajectory_start_time = time.time()

    t_thread = threading.Thread(target=input_thread_func, daemon=True)
    t_thread.start()

    Kp = 4.0
    dt = 0.02
    MAX_VEL = 100.0  # mm/s

    try:
        while running:
            loop_start = time.time()

            t_elapsed = loop_start - trajectory_start_time
            x_target = current_trajectory(t_elapsed)

            q_curr = []
            for dxl_id in DXL_IDS:
                pos, _, _ = packetHandler.read4ByteTxRx(
                    portHandler, dxl_id, ADDR_PRESENT_POSITION
                )
                q_curr.append(pos)
            q_curr_rad = kin.tick_to_rad(q_curr)
            x_curr = kin.forward_kinematics(q_curr_rad)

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

            q_dot_ticks = kin.rad_to_vel_tick(q_dot)
            for dxl_id, target_vel in zip(DXL_IDS, q_dot_ticks):
                clamped_vel = int(np.clip(target_vel, -1023, 1023))
                packetHandler.write4ByteTxRx(
                    portHandler, dxl_id, ADDR_GOAL_VELOCITY, clamped_vel & 0xFFFFFFFF
                )

            elapsed = time.time() - loop_start
            if elapsed < dt:
                time.sleep(dt - elapsed)

    except KeyboardInterrupt:
        pass
    finally:
        print("\nモータを停止します...")
        for dxl_id in DXL_IDS:
            packetHandler.write4ByteTxRx(
                portHandler, dxl_id, ADDR_GOAL_VELOCITY, 0
            )
            packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, 0)
        portHandler.closePort()


if __name__ == "__main__":
    main()