import os
import re
import sys
import numpy as np

from google import genai
from google.genai import types


# ロケール起因のエラー対策
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")


# APIキーは環境変数から取得する。
API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY が設定されていません。"
        "\n例: export GEMINI_API_KEY='your-api-key'"
    )


MODEL = "gemini-3.5-flash-lite"


# 公式クライアントの初期化
client = genai.Client(api_key=API_KEY)


SYSTEM_PROMPT = """
You are a 4-DOF robot arm (S, L, U, B pitch joint) trajectory generator.
Generate a Python function `get_trajectory(t)` based on the user's request.

Rules:
1. Function signature: `def get_trajectory(t: float) -> np.ndarray:`
2. Return a 4-element numpy array [x, y, z, pitch] where:
   - x, y, z are position in mm.
   - pitch is the hand orientation (pitch angle) in radians (between -1.57 and 1.57 rad).
3. `t` is elapsed time in seconds (0.0 to 10.0 seconds).
4. Motion workspace bounds:
   - X: [-100.0, 100.0] mm
   - Y: [80.0, 180.0] mm
   - Z: [0.0, 120.0] mm
   - Pitch: [-1.57, 1.57] rad
5. Generate smooth, continuous curves using math functions like sin, cos.
6. Output ONLY executable Python code inside a markdown code block (```python ... ```). Do not include any text explanations.
"""


class SafeTrajectoryWrapper:

    def __init__(
        self,
        traj_func,
        x_bounds=(-120.0, 120.0),
        y_bounds=(60.0, 200.0),
        z_bounds=(0.0, 150.0),
        pitch_bounds=(-np.pi / 2, np.pi / 2),
    ):
        self.traj_func = traj_func
        self.x_min, self.x_max = x_bounds
        self.y_min, self.y_max = y_bounds
        self.z_min, self.z_max = z_bounds
        self.pitch_min, self.pitch_max = pitch_bounds

    def __call__(self, t: float) -> np.ndarray:
        raw_target = self.traj_func(t)

        # 4要素の配列 [x, y, z, pitch] であることを確認
        raw_target = np.asarray(raw_target, dtype=float)
        if raw_target.shape != (4,):
            raise ValueError(
                f"get_trajectory(t) の戻り値は4要素の配列 [x, y, z, pitch] である必要があります: shape={raw_target.shape}"
            )

        x = np.clip(raw_target[0], self.x_min, self.x_max)
        y = np.clip(raw_target[1], self.y_min, self.y_max)
        z = np.clip(raw_target[2], self.z_min, self.z_max)
        pitch = np.clip(raw_target[3], self.pitch_min, self.pitch_max)

        return np.array([x, y, z, pitch], dtype=float)


def generate_trajectory_function(user_prompt: str):
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=f"User Motion Request: {user_prompt}",
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.7,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True
                ),
            ),
        )

        content = response.text

        if not content:
            raise RuntimeError("Geminiから空のレスポンスが返されました。")

    except Exception as err:
        raise RuntimeError(f"Gemini API通信エラー: {err}") from err

    match = re.search(r"```python\s*(.*?)\s*```", content, re.DOTALL)
    code_str = match.group(1) if match else content

    local_env = {"np": np}

    try:
        exec(code_str, local_env)
    except Exception as err:
        raise RuntimeError(
            f"LLMが生成したPythonコードの実行に失敗しました: {err}"
        ) from err

    if "get_trajectory" in local_env and callable(local_env["get_trajectory"]):
        return SafeTrajectoryWrapper(local_env["get_trajectory"])

    raise ValueError(
        "生成されたコードに get_trajectory 関数が含まれていません。"
    )