import os
import re
import sys
import warnings
import numpy as np

# OSのロケールに関わらず標準入出力を強制UTF-8化（ASCIIエラーの回避）
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")

from google import genai
from google.genai import types

# SDKの不要な警告ログを非表示
warnings.filterwarnings("ignore")

API_KEY = os.environ.get(
    "GEMINI_API_KEY", "ここに取得したGemini_APIキーを貼り付け"
)
client = genai.Client(api_key=API_KEY)

# 英語のシステムプロンプト（エラー防止＆LLMのコード生成精度向上）
SYSTEM_PROMPT = """
You are a 3-DOF robot arm trajectory generator.
Generate a Python function `get_trajectory(t)` based on the user's request.

Rules:
1. Function signature: `def get_trajectory(t: float) -> np.ndarray:`
2. Return a 3-element numpy array [x, y, z] in mm.
3. `t` is elapsed time in seconds (0.0 to 10.0 seconds).
4. Motion workspace bounds (mm): X[-100.0, 100.0], Y[80.0, 180.0], Z[0.0, 120.0].
5. Generate smooth, continuous curves using math functions like sin, cos.
6. Output ONLY executable Python code inside a markdown code block (```python ... ```). Do not include any text explanations.
"""


class SafeTrajectoryWrapper:

    def __init__(
        self,
        traj_func,
        x_bounds=(-120, 120),
        y_bounds=(60, 200),
        z_bounds=(0, 150),
    ):
        self.traj_func = traj_func
        self.x_min, self.x_max = x_bounds
        self.y_min, self.y_max = y_bounds
        self.z_min, self.z_max = z_bounds

    def __call__(self, t: float) -> np.ndarray:
        raw_pos = self.traj_func(t)
        x = np.clip(raw_pos[0], self.x_min, self.x_max)
        y = np.clip(raw_pos[1], self.y_min, self.y_max)
        z = np.clip(raw_pos[2], self.z_min, self.z_max)
        return np.array([x, y, z])


def generate_trajectory_function(user_prompt: str):
    response = client.models.generate_content(
        model="gemini-1.5-flash",
        contents=f"User Motion Request: {user_prompt}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.7,
        ),
    )

    content = response.text or ""
    match = re.search(r"```python\s*(.*?)\s*```", content, re.DOTALL)
    code_str = match.group(1) if match else content

    local_env = {"np": np}
    exec(code_str, local_env)

    if "get_trajectory" in local_env:
        return SafeTrajectoryWrapper(local_env["get_trajectory"])
    else:
        raise ValueError(
            "生成されたコードに get_trajectory 関数が含まれていません。"
        )