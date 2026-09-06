import numpy as np

# --- ロボットモデルパラメータ ---
L0 = 50.0   # S軸 - L軸間の高さ (mm)
L1 = 94.5   # L軸 - U軸間距離 (mm)
L2 = 100.0  # U軸 - 手先先端距離 (mm)

# 軸の回転方向フラグ ( [S, L, U] -> L軸のみ反転 )
DIRECTION = np.array([1, -1, 1])

CENTER_TICK = 2048
RAD2TICK = 2048.0 / np.pi
TICK2RAD = np.pi / 2048.0

def tick_to_rad(tick):
    return (np.array(tick) - CENTER_TICK) * TICK2RAD * DIRECTION

def rad_to_tick(rad):
    return np.int32(CENTER_TICK + (np.array(rad) * DIRECTION) * RAD2TICK)

def rad_to_deg(rad):
    return np.degrees(rad)

def forward_kinematics(q):
    """順運動学 (FK): X軸・Y軸の正負符号を反転したモデル"""
    q1 = q[0] + np.pi / 2
    q2, q3 = q[1], q[2]
    
    r = L1 * np.sin(q2) + L2 * np.sin(q2 + q3)
    
    # X, Y の出力符号を反転
    x = -r * np.cos(q1)
    y = -r * np.sin(q1)
    z = L0 + L1 * np.cos(q2) + L2 * np.cos(q2 + q3)
    return np.array([x, y, z])

def get_jacobian(q):
    """幾何学ヤコビ行列の計算 (X軸・Y軸符号反転版)"""
    q1 = q[0] + np.pi / 2
    q2, q3 = q[1], q[2]
    
    r = L1 * np.sin(q2) + L2 * np.sin(q2 + q3)
    dr_dq2 = L1 * np.cos(q2) + L2 * np.cos(q2 + q3)
    dr_dq3 = L2 * np.cos(q2 + q3)
    
    dz_dq2 = -L1 * np.sin(q2) - L2 * np.sin(q2 + q3)
    dz_dq3 = -L2 * np.sin(q2 + q3)
    
    # 偏微分における X行(1行目) と Y行(2行目) の符号を反転
    J = np.array([
        [ r * np.sin(q1), -dr_dq2 * np.cos(q1), -dr_dq3 * np.cos(q1)],
        [-r * np.cos(q1), -dr_dq2 * np.sin(q1), -dr_dq3 * np.sin(q1)],
        [ 0,               dz_dq2,              dz_dq3]
    ])
    return J