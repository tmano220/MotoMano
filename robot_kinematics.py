import numpy as np

# --- ロボットモデルパラメータ ---
L1 = 94.5   # L軸 - U軸間距離 (mm)
L2 = 100.0  # U軸 - 手先先端距離 (mm)

CENTER_TICK = 2048
RAD2TICK = 2048.0 / np.pi
TICK2RAD = np.pi / 2048.0

def tick_to_rad(tick):
    """パルス値をラジアンに変換"""
    return (np.array(tick) - CENTER_TICK) * TICK2RAD

def rad_to_tick(rad):
    """ラジアンをパルス値に変換"""
    return np.int32(CENTER_TICK + np.array(rad) * RAD2TICK)

def rad_to_deg(rad):
    """ラジアンを度数(deg)に変換"""
    return np.degrees(rad)

def forward_kinematics(q):
    """順運動学 (FK): 関節角度 q [rad] から手先位置 [x, y, z] mm を計算"""
    q1, q2, q3 = q[0], q[1], q[2]
    r = L1 * np.cos(q2) + L2 * np.cos(q2 + q3)
    
    x = r * np.cos(q1)
    y = r * np.sin(q1)
    z = L1 * np.sin(q2) + L2 * np.sin(q2 + q3)
    return np.array([x, y, z])

def get_jacobian(q):
    """幾何学ヤコビ行列の計算"""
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