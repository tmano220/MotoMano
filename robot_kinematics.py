import numpy as np

# --- ロボットモデルパラメータ ---
L0 = 0.0    # S軸 - L軸間の高さ (mm)
L1 = 100.0  # L軸 - U軸間距離 (mm)
L2 = 100.0  # U軸 - 手先先端距離 (mm)

# 各軸の角度制限 (S軸, L軸, U軸) [rad] (※ 必要に応じて角度範囲を変更してください)
Q_MIN = np.radians([-360.0, -100.0, -100.0])
Q_MAX = np.radians([ 360.0,  100.0,  100.0])

# 軸の回転方向フラグ
DIRECTION = np.array([1, -1, 1])

CENTER_TICK = 2048
RAD2TICK = 2048.0 / np.pi
TICK2RAD = np.pi / 2048.0

# XM540 速度単位変換 (1 unit = 0.229 rpm)
RAD2VEL = (60.0 / (2.0 * np.pi)) / 0.229

def tick_to_rad(tick):
    return (np.array(tick) - CENTER_TICK) * TICK2RAD * DIRECTION

def rad_to_tick(rad):
    return np.int32(CENTER_TICK + (np.array(rad) * DIRECTION) * RAD2TICK)

def rad_to_vel_tick(q_dot):
    """角速度 [rad/s] を Dynamixel Goal Velocity パルス値に変換"""
    vel_ticks = q_dot * DIRECTION * RAD2VEL
    return np.int32(vel_ticks)

def rad_to_deg(rad):
    return np.degrees(rad)

def forward_kinematics(q):
    """順運動学 (FK): S軸-90°/L,U=0°垂直/X,Y符号反転"""
    q1 = q[0] + np.pi / 2
    q2, q3 = q[1], q[2]
    
    r = L1 * np.sin(q2) + L2 * np.sin(q2 + q3)
    
    x = -r * np.cos(q1)
    y = -r * np.sin(q1)
    z = L0 + L1 * np.cos(q2) + L2 * np.cos(q2 + q3)
    return np.array([x, y, z])

def get_jacobian(q):
    """幾何学ヤコビ行列の計算"""
    q1 = q[0] + np.pi / 2
    q2, q3 = q[1], q[2]
    
    r = L1 * np.sin(q2) + L2 * np.sin(q2 + q3)
    dr_dq2 = L1 * np.cos(q2) + L2 * np.cos(q2 + q3)
    dr_dq3 = L2 * np.cos(q2 + q3)
    
    dz_dq2 = -L1 * np.sin(q2) - L2 * np.sin(q2 + q3)
    dz_dq3 = -L2 * np.sin(q2 + q3)
    
    J = np.array([
        [ r * np.sin(q1), -dr_dq2 * np.cos(q1), -dr_dq3 * np.cos(q1)],
        [-r * np.cos(q1), -dr_dq2 * np.sin(q1), -dr_dq3 * np.sin(q1)],
        [ 0,               dz_dq2,              dz_dq3]
    ])
    return J