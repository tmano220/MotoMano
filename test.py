import time
import threading
import sys
import numpy as np
from dynamixel_sdk import *

# --- 設定パラメータ ---
DEVICENAME            = '/dev/ttyUSB0'  # U2D2のデバイスパス
BAUDRATE              = 1000000         # 1 Mbps
PROTOCOL_VERSION      = 2.0

DXL_IDS               = [1, 2, 3]       # ID1: S軸, ID2: L軸, ID3: U軸
ADDR_TORQUE_ENABLE    = 64
ADDR_GOAL_POSITION    = 116
ADDR_PRESENT_POSITION = 132

# リンク長 (mm)
L1 = 94.5   # L軸 - U軸間距離
L2 = 100.0  # U軸 - 手先先端距離（実機に合わせて変更してください）

# 1回の入力で移動する距離 (mm)
STEP_SIZE = 5.0  

# パルス・ラジアン変換 (XM540: 4096 discrete steps = 2π rad)
CENTER_TICK = 2048
RAD2TICK = 2048.0 / np.pi
TICK2RAD = np.pi / 2048.0

# グローバル変数（スレッド間共有）
x_target = np.array([0.0, 0.0, 0.0])
running = True

def tick_to_rad(tick):
    return (np.array(tick) - CENTER_TICK) * TICK2RAD

def rad_to_tick(rad):
    return np.int32(CENTER_TICK + np.array(rad) * RAD2TICK)

# 順運動学 (FK)
def forward_kinematics(q):
    q1, q2, q3 = q[0], q[1], q[2]
    r = L1 * np.cos(q2) + L2 * np.cos(q2 + q3)
    
    x = r * np.cos(q1)
    y = r * np.sin(q1)
    z = L1 * np.sin(q2) + L2 * np.sin(q2 + q3)
    return np.array([x, y, z])

# 幾何学ヤコビ行列 (Jacobian)
def get_jacobian(q):
    q1, q2, q3 = q[0], q[1], q[2]
    
    r = L1 * np.cos(q2) + L2 * np.cos(q2 + q3)
    dr_dq2 = -L1 * np.sin(q2) - L2 * np.sin(q2 + q3)
    dr_dq3 = -L2 * np.sin(q2 + q3)
    
    dz_dq2 = L1 * np.cos(q2) + L2 * np.cos(q2 + q3)
    dz_dq3 = L2 * np.cos(q2 + q3)
    
    J = np.array([
        [-r * np.sin(q1), dr_dq2 * np.cos(q1), dr_dq3 * np.cos(q1)],
        [ r * np.cos(q1), dr_dq2 * np.sin(q1), dr_dq3 * np.sin(q1)],
        [ 0,              dz_dq2,             dz_dq3]
    ])
    return J

# キーボード入力を受け付けるスレッド関数
def keyboard_listener():
    global x_target, running
    print("\n--- 操作方法 ---")
    print(" x+ / x- : X軸方向に移動 (+/- 5mm)")
    print(" y+ / y- : Y軸方向に移動 (+/- 5mm)")
    print(" z+ / z- : Z軸方向に移動 (+/- 5mm)")
    print(" q       : プログラム終了")
    print("----------------\n")

    while running:
        try:
            cmd = input("コマンド入力 > ").strip().lower()
            if not running:
                break
                
            if cmd == 'x+':
                x_target[0] += STEP_SIZE
            elif cmd == 'x-':
                x_target[0] -= STEP_SIZE
            elif cmd == 'y+':
                x_target[1] += STEP_SIZE
            elif cmd == 'y-':
                x_target[1] -= STEP_SIZE
            elif cmd == 'z+':
                x_target[2] += STEP_SIZE
            elif cmd == 'z-':
                x_target[2] -= STEP_SIZE
            elif cmd == 'q':
                print("終了コマンドを受信しました。")
                running = False
                break
            else:
                print("無効なコマンドです。(例: x+, x-, y+, y-, z+, z-, q)")
                continue

            print(f"-> 新しい目標位置 [X, Y, Z]: [{x_target[0]:.1f}, {x_target[1]:.1f}, {x_target[2]:.1f}] mm")

        except EOFError:
            break

def main():
    global x_target, running

    portHandler = PortHandler(DEVICENAME)
    packetHandler = PacketHandler(PROTOCOL_VERSION)

    if not portHandler.openPort() or not portHandler.setBaudRate(BAUDRATE):
        print("通信ポートのセットアップに失敗しました")
        return

    # トルクON
    for dxl_id in DXL_IDS:
        packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, 1)

    # 1. 現在位置の読み取りと初期目標手先位置の計算 (FK)
    q_init = []
    for dxl_id in DXL_IDS:
        pos, _, _ = packetHandler.read4ByteTxRx(portHandler, dxl_id, ADDR_PRESENT_POSITION)
        q_init.append(pos)
    
    q_init_rad = tick_to_rad(q_init)
    x_target = forward_kinematics(q_init_rad)
    print(f"\n初期手先位置を設定しました [X, Y, Z]: [{x_target[0]:.1f}, {x_target[1]:.1f}, {x_target[2]:.1f}] mm")

    # 2. キーボード入力用のスレッドを開始
    input_thread = threading.Thread(target=keyboard_listener, daemon=True)
    input_thread.start()

    # 制御パラメータ
    Kp = 3.0       # Pゲイン
    dt = 0.02      # 制御周期 (50 Hz)
    MAX_VEL = 50.0 # 最高手先速度制限 (mm/s) 安全のため

    print("分解速度法による制御を開始します...")

    try:
        while running:
            start_time = time.time()

            # A. 現在角度の取得
            q_curr = []
            for dxl_id in DXL_IDS:
                pos, _, _ = packetHandler.read4ByteTxRx(portHandler, dxl_id, ADDR_PRESENT_POSITION)
                q_curr.append(pos)
            q_curr_rad = tick_to_rad(q_curr)

            # B. 現在の手先位置計算 (FK)
            x_curr = forward_kinematics(q_curr_rad)

            # C. 手先位置誤差と目標速度の計算
            error = x_target - x_curr
            v_ref = Kp * error  # P制御

            # 急激な動作を防ぐため速度を制限（セーフティ）
            v_norm = np.linalg.norm(v_ref)
            if v_norm > MAX_VEL:
                v_ref = (v_ref / v_norm) * MAX_VEL

            # D. 分解速度法: q_dot = J^-1 * v
            J = get_jacobian(q_curr_rad)
            J_inv = np.linalg.pinv(J)  # 疑似逆行列 (特異点回避)
            q_dot = J_inv @ v_ref

            # E. 次ステップの関節角度更新と送信
            q_next_rad = q_curr_rad + q_dot * dt
            q_next_tick = rad_to_tick(q_next_rad)

            for dxl_id, target_tick in zip(DXL_IDS, q_next_tick):
                # 角度制限（安全ガード: 0〜4095）
                clamped_tick = int(np.clip(target_tick, 0, 4095))
                packetHandler.write4ByteTxRx(portHandler, dxl_id, ADDR_GOAL_POSITION, clamped_tick)

            # F. 周期調整 (50Hz)
            elapsed = time.time() - start_time
            if elapsed < dt:
                time.sleep(dt - elapsed)

    except KeyboardInterrupt:
        print("\nキーボード中断を検知しました")

    finally:
        running = False
        print("\nトルクをオフにして安全に終了します...")
        for dxl_id in DXL_IDS:
            packetHandler.write1ByteTxRx(portHandler, dxl_id, ADDR_TORQUE_ENABLE, 0)
        portHandler.closePort()

if __name__ == '__main__':
    main()