"""Photomo のバーチャルスタジオ（MuJoCo）。

実機がなくても「首を動かすと構図が変わる」を確かめるための 3D 環境です。
部屋・机・机の上のロボット・向かいに立つ人（マネキン）を置き、ロボットの頭の
位置に付けた仮想カメラの映像を Photomo に渡します。

    uv run --extra sim python main.py --sim --mock      # AI なしで通し確認
    uv run --extra sim python main.py --sim             # 本物の AI に仮想カメラの映像を見せる
    uv run --extra sim python sim_studio.py             # スタジオの見た目だけ画像に書き出す

注意:
- ロボットは寸法を仮置きした「代役」です。公式の 3D モデル（docs-site の palmimo.glb）は
  表示専用ライセンスで、形や寸法の流用が禁止されているため使っていません。
- カメラの画角（HFOV_DEG）と高さ（CAMERA_HEIGHT）は仮の値です。実機で測ったら直してください。
- 首は左右 → 上下の 2 軸に単純化しています（実機は上下 2 関節 + 左右）。動きの速さや
  ガタつきは再現していません。確かめられるのは構図（どこが写るか）だけです。
"""

from __future__ import annotations

import math
import os
import sys

# 画面のない Linux では EGL で描く。Mac / Windows は既定のままで動く。
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

# ---- 仮置きの値（実機で測ったら直す） ----
WIDTH, HEIGHT = 1296, 972  # SDK の HeadCamera が返す大きさ（4:3）
VFOV_DEG = 55.0  # 仮: カメラの上下の画角
HFOV_DEG = math.degrees(2 * math.atan(math.tan(math.radians(VFOV_DEG / 2)) * WIDTH / HEIGHT))
DESK_HEIGHT = 0.72
CAMERA_HEIGHT = 0.20  # 仮: 机の天板からカメラまでの高さ

# ---- 被写体の初期位置（ロボットから見て右に寄っていて、頭が少し切れる） ----
SUBJECT_DISTANCE = 1.3
SUBJECT_RIGHT = 0.38

# ---- 構図の目標 ----
HEAD_TOP_TARGET = 0.14  # 頭のてっぺんを、画面の上から 14% の位置に置く
DEADBAND_DEG = 2.0  # これより小さいずれは直さない

STUDIO_XML = f"""
<mujoco model="photomo_studio">
  <visual>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.42 0.42 0.44" diffuse="0.25 0.25 0.25" specular="0 0 0"/>
    <map znear="0.02"/>
  </visual>
  <asset>
    <texture name="wood" type="2d" builtin="flat" rgb1="0.72 0.58 0.42" width="64" height="64"/>
    <material name="floor" rgba="0.74 0.62 0.48 1" specular="0.1"/>
    <material name="wall" rgba="0.93 0.91 0.87 1" specular="0"/>
    <material name="desk" rgba="0.86 0.80 0.70 1" specular="0.2"/>
    <material name="rug" rgba="0.62 0.68 0.72 1" specular="0"/>
    <material name="leaf" rgba="0.30 0.52 0.34 1" specular="0.1"/>
    <material name="pot" rgba="0.80 0.52 0.38 1"/>
    <material name="shelf" rgba="0.55 0.42 0.30 1"/>
    <material name="window" rgba="0.86 0.93 1.0 1" emission="0.9"/>
    <material name="frame" rgba="0.98 0.98 0.98 1"/>
    <material name="skin" rgba="0.93 0.76 0.65 1" specular="0.05"/>
    <material name="hair" rgba="0.16 0.12 0.10 1" specular="0.2"/>
    <material name="top" rgba="0.96 0.95 0.92 1" specular="0"/>
    <material name="denim" rgba="0.33 0.43 0.60 1" specular="0"/>
    <material name="shoe" rgba="0.15 0.15 0.16 1"/>
    <material name="robot" rgba="0.95 0.95 0.93 1" specular="0.3"/>
    <material name="robot_dark" rgba="0.18 0.18 0.20 1" specular="0.4"/>
    <material name="robot_leg" rgba="0.80 0.68 0.50 1"/>
  </asset>
  <worldbody>
    <!-- 光: 窓側からの主光源と、反対側の弱い補助光 -->
    <light name="key" pos="0.6 2.2 2.6" dir="0.2 -0.75 -0.65" diffuse="0.80 0.78 0.72" specular="0.1 0.1 0.1" castshadow="true"/>
    <light name="fill" pos="-0.5 -1.8 2.2" dir="0.5 0.6 -0.6" diffuse="0.22 0.24 0.28" specular="0 0 0" castshadow="false"/>

    <!-- 部屋 -->
    <geom name="floor" type="plane" size="3 3 0.1" material="floor"/>
    <geom name="wall_back" type="box" pos="3.0 0 1.3" size="0.02 3 1.3" material="wall"/>
    <geom name="wall_left" type="box" pos="0 3.0 1.3" size="3 0.02 1.3" material="wall"/>
    <geom name="wall_right" type="box" pos="0 -3.0 1.3" size="3 0.02 1.3" material="wall"/>
    <geom name="wall_behind" type="box" pos="-1.2 0 1.3" size="0.02 3 1.3" material="wall"/>
    <geom name="ceiling" type="box" pos="0.9 0 2.62" size="2.2 3 0.02" material="wall"/>
    <geom name="rug" type="box" pos="1.5 -0.2 0.005" size="0.9 0.7 0.005" material="rug"/>
    <!-- 奥の壁の窓 -->
    <geom name="window_frame" type="box" pos="2.975 0.9 1.45" size="0.01 0.62 0.72" material="frame"/>
    <geom name="window" type="box" pos="2.965 0.9 1.45" size="0.01 0.56 0.66" material="window"/>
    <geom name="window_bar" type="box" pos="2.955 0.9 1.45" size="0.01 0.02 0.66" material="frame"/>
    <!-- 棚と観葉植物 -->
    <geom name="shelf_body" type="box" pos="2.8 -1.1 0.45" size="0.18 0.45 0.45" material="shelf"/>
    <geom name="shelf_book1" type="box" pos="2.74 -1.3 1.02" size="0.10 0.03 0.12" rgba="0.75 0.35 0.30 1"/>
    <geom name="shelf_book2" type="box" pos="2.74 -1.23 1.00" size="0.10 0.03 0.10" rgba="0.90 0.78 0.45 1"/>
    <geom name="shelf_book3" type="box" pos="2.74 -1.16 1.03" size="0.10 0.03 0.13" rgba="0.35 0.50 0.55 1"/>
    <geom name="pot" type="cylinder" pos="2.55 -0.2 0.17" size="0.15 0.17" material="pot"/>
    <geom name="leaf1" type="ellipsoid" pos="2.55 -0.2 0.75" size="0.10 0.24 0.42" material="leaf"/>
    <geom name="leaf2" type="ellipsoid" pos="2.52 -0.05 0.62" size="0.20 0.08 0.30" euler="0 0.5 0.3" material="leaf"/>
    <geom name="leaf3" type="ellipsoid" pos="2.52 -0.36 0.66" size="0.20 0.08 0.32" euler="0 -0.5 -0.3" material="leaf"/>

    <!-- 机 -->
    <geom name="desk_top" type="box" pos="0 0 {DESK_HEIGHT - 0.015}" size="0.35 0.6 0.015" material="desk"/>
    <geom name="desk_leg1" type="box" pos="0.31 0.56 0.35" size="0.02 0.02 0.35" material="desk"/>
    <geom name="desk_leg2" type="box" pos="0.31 -0.56 0.35" size="0.02 0.02 0.35" material="desk"/>
    <geom name="desk_leg3" type="box" pos="-0.31 0.56 0.35" size="0.02 0.02 0.35" material="desk"/>
    <geom name="desk_leg4" type="box" pos="-0.31 -0.56 0.35" size="0.02 0.02 0.35" material="desk"/>

    <!-- ロボット（代役）。前は +X、左は +Y -->
    <body name="robot" pos="0 0 {DESK_HEIGHT}">
      <geom name="r_body" type="ellipsoid" pos="0 0 0.07" size="0.075 0.065 0.035" material="robot"/>
      <geom name="r_leg1" type="capsule" fromto="0.05 0.05 0.07  0.11 0.12 0.0" size="0.010" material="robot_leg"/>
      <geom name="r_leg2" type="capsule" fromto="0.00 0.06 0.07  0.00 0.15 0.0" size="0.010" material="robot_leg"/>
      <geom name="r_leg3" type="capsule" fromto="-0.05 0.05 0.07  -0.11 0.12 0.0" size="0.010" material="robot_leg"/>
      <geom name="r_leg4" type="capsule" fromto="0.05 -0.05 0.07  0.11 -0.12 0.0" size="0.010" material="robot_leg"/>
      <geom name="r_leg5" type="capsule" fromto="0.00 -0.06 0.07  0.00 -0.15 0.0" size="0.010" material="robot_leg"/>
      <geom name="r_leg6" type="capsule" fromto="-0.05 -0.05 0.07  -0.11 -0.12 0.0" size="0.010" material="robot_leg"/>
      <geom name="r_neck" type="capsule" fromto="0 0 0.09  0 0 {CAMERA_HEIGHT - 0.04}" size="0.014" material="robot_dark"/>
      <body name="neck_yaw" pos="0 0 {CAMERA_HEIGHT}">
        <joint name="neck_yaw" type="hinge" axis="0 0 -1" range="-26 26"/>
        <geom name="r_neck_top" type="sphere" pos="0 0 -0.03" size="0.018" material="robot_dark"/>
        <body name="head">
          <joint name="neck_pitch" type="hinge" axis="0 1 0" range="-37 26"/>
          <geom name="r_head" type="box" size="0.035 0.055 0.042" material="robot"/>
          <geom name="r_face" type="box" pos="0.036 0 0" size="0.002 0.046 0.033" material="robot_dark"/>
          <camera name="head_cam" pos="0.04 0 0" xyaxes="0 -1 0 0 0 1" fovy="{VFOV_DEG}"/>
        </body>
      </body>
    </body>

    <!-- 被写体（マネキン）。mocap なので自由に動かせる。体の前は -X（ロボットのほうを向く） -->
    <body name="subject" mocap="true" pos="{SUBJECT_DISTANCE} {-SUBJECT_RIGHT} 0">
      <geom name="s_head" type="sphere" pos="0 0 1.50" size="0.105" material="skin"/>
      <geom name="s_hair" type="ellipsoid" pos="0.025 0 1.535" size="0.105 0.112 0.095" material="hair"/>
      <geom name="s_hair_back" type="ellipsoid" pos="0.06 0 1.40" size="0.06 0.10 0.16" material="hair"/>
      <geom name="s_neck" type="capsule" fromto="0 0 1.33  0 0 1.40" size="0.045" material="skin"/>
      <geom name="s_torso" type="capsule" fromto="0 0 1.00  0 0 1.25" size="0.125" material="top"/>
      <geom name="s_shoulders" type="capsule" fromto="0 -0.17 1.29  0 0.17 1.29" size="0.065" material="top"/>
      <geom name="s_arm_l" type="capsule" fromto="0 0.21 1.26  -0.02 0.24 0.98" size="0.045" material="top"/>
      <geom name="s_arm_r" type="capsule" fromto="0 -0.21 1.26  -0.02 -0.24 0.98" size="0.045" material="top"/>
      <geom name="s_forearm_l" type="capsule" fromto="-0.02 0.24 0.98  -0.07 0.23 0.74" size="0.038" material="skin"/>
      <geom name="s_forearm_r" type="capsule" fromto="-0.02 -0.24 0.98  -0.07 -0.23 0.74" size="0.038" material="skin"/>
      <geom name="s_hips" type="capsule" fromto="0 -0.06 0.90  0 0.06 0.90" size="0.105" material="denim"/>
      <geom name="s_leg_l" type="capsule" fromto="0 0.09 0.86  0 0.10 0.10" size="0.075" material="denim"/>
      <geom name="s_leg_r" type="capsule" fromto="0 -0.09 0.86  0 -0.10 0.10" size="0.075" material="denim"/>
      <geom name="s_shoe_l" type="box" pos="-0.05 0.10 0.035" size="0.12 0.05 0.035" material="shoe"/>
      <geom name="s_shoe_r" type="box" pos="-0.05 -0.10 0.035" size="0.12 0.05 0.035" material="shoe"/>
    </body>

    <!-- スタジオ全体を見るカメラ（確認用） -->
    <camera name="overview" pos="-0.75 -2.3 2.0" xyaxes="0.89 -0.45 0 0.2 0.39 0.9" fovy="50"/>
  </worldbody>
</mujoco>
"""


class VirtualStudio:
    """バーチャルスタジオ本体。描画は必ず作ったスレッド（メインスレッド）から呼ぶこと。

    ブラウザのライブ表示など別スレッドからは frame（最後に描いた映像）だけを読む。
    """

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_string(STUDIO_XML)
        self.data = mujoco.MjData(self.model)
        self._renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self._yaw_adr = self.model.joint("neck_yaw").qposadr[0]
        self._pitch_adr = self.model.joint("neck_pitch").qposadr[0]
        subject = self.model.body("subject").id
        self._subject_geoms = np.array([g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == subject])
        self._head_geoms = np.array([self.model.geom(n).id for n in ("s_head", "s_hair")])
        self.subject_turn_deg = 0.0
        self._pending: str | None = None
        self.frame = None
        self.refresh()

    # ---- 動かす ----

    def set_neck(self, yaw_deg: float, pitch_deg: float) -> None:
        """首の角度を決める。yaw は右が正、pitch は下が正（Photomo と同じ向き）。"""
        self.data.qpos[self._yaw_adr] = math.radians(yaw_deg)
        self.data.qpos[self._pitch_adr] = math.radians(pitch_deg)
        self.refresh()

    def place_subject(self, distance: float | None = None, right: float | None = None, turn_deg: float | None = None) -> None:
        """被写体を置き直す。distance は前後（m）、right はロボットから見て右（m）、turn_deg は体の向き。"""
        pos = self.data.mocap_pos[0]
        if distance is not None:
            pos[0] = distance
        if right is not None:
            pos[1] = -right
        if turn_deg is not None:
            self.subject_turn_deg = turn_deg
        half = math.radians(self.subject_turn_deg) / 2
        self.data.mocap_quat[0] = [math.cos(half), 0, 0, math.sin(half)]
        self.refresh()

    def user_reacts(self) -> None:
        """直前のアドバイスに、被写体が従ったことにする（シミュレーション用の仮の動き）。"""
        if self._pending == "turn":
            self.place_subject(turn_deg=25.0)
        elif self._pending == "left":
            self.place_subject(right=-self.data.mocap_pos[0][1] - 0.2)
        elif self._pending == "right":
            self.place_subject(right=-self.data.mocap_pos[0][1] + 0.2)
        self._pending = None

    # ---- 描く ----

    def refresh(self) -> None:
        """いまの状態でロボットの目線の映像を描き直す（BGR、OpenCV と同じ並び）。"""
        mujoco.mj_forward(self.model, self.data)
        self._renderer.update_scene(self.data, "head_cam")
        self.frame = np.ascontiguousarray(self._renderer.render()[:, :, ::-1])

    def overview(self):
        """スタジオ全体を斜め上から見た絵（BGR）。"""
        self._renderer.update_scene(self.data, "overview")
        return np.ascontiguousarray(self._renderer.render()[:, :, ::-1])

    # ---- 構図を測る（AI の代わりに、画面のどこに人が写っているかを数える） ----

    def analyze(self, yaw_at_limit: bool = False) -> dict:
        """Photomo の Director.direct() と同じ形で、構図のずれから首の調整量を返す。"""
        self._renderer.enable_segmentation_rendering()
        self._renderer.update_scene(self.data, "head_cam")
        ids = self._renderer.render()[:, :, 0]
        self._renderer.disable_segmentation_rendering()

        body = np.isin(ids, self._subject_geoms)
        if body.sum() < 0.002 * ids.size:
            return {"subject_found": False, "match_score": 0, "observation": "人が写っていない",
                    "advice": "カメラの前に来てみて", "expression": "THINKING"}

        head = np.isin(ids, self._head_geoms)
        target = head if head.sum() > 50 else body
        rows, cols = np.nonzero(target)
        center_x = cols.mean() / WIDTH
        top = rows.min() / HEIGHT
        head_cut = rows.min() == 0 or head.sum() <= 50

        yaw_error = (center_x - 0.5) * HFOV_DEG  # 右にずれていたら正
        pitch_error = (top - HEAD_TOP_TARGET) * VFOV_DEG  # 頭が上すぎたら負（上を向く）
        if head_cut:
            pitch_error = min(pitch_error, -8.0)
        yaw_delta = round(yaw_error) if abs(yaw_error) > DEADBAND_DEG else 0
        pitch_delta = round(pitch_error) if abs(pitch_error) > DEADBAND_DEG else 0
        framed = yaw_delta == 0 and pitch_delta == 0
        angled = abs(self.subject_turn_deg) > 10
        score = max(0, round(100 - 2.5 * abs(yaw_error) - 2.5 * abs(pitch_error) - (0 if angled else 15)))

        side = "右" if yaw_error > 0 else "左"
        notes = []
        if yaw_delta:
            notes.append(f"{side}に{abs(yaw_error):.0f}度ずれ")
        if head_cut:
            notes.append("頭が切れている")
        elif pitch_delta:
            notes.append("頭上の余白が" + ("狭い" if pitch_error < 0 else "広い"))
        observation = "、".join(notes) or ("構図よし、体は正面" if not angled else "構図よし、体は斜め")

        if not framed:
            if yaw_delta and yaw_at_limit:
                self._pending = "left" if yaw_error > 0 else "right"
                advice = f"もう少し{'左' if yaw_error > 0 else '右'}に寄ってみて"
            else:
                advice = "そのまま、こっちで構図を合わせるね"
            expression = "THINKING"
        elif not angled:
            self._pending = "turn"
            advice = "いいね、身体を少し斜めにしてみよう"
            expression = "IDEA"
        else:
            advice = "そのポーズいいね"
            expression = "HAPPY"
        return {"subject_found": True, "match_score": score, "observation": observation, "advice": advice,
                "neck_yaw_delta": yaw_delta, "neck_pitch_delta": pitch_delta, "expression": expression,
                "ready": framed and angled}


def main() -> None:
    """スタジオの見た目を画像に書き出す（首を動かす前と後）。"""
    import cv2
    from pathlib import Path

    out = Path(__file__).resolve().parent / "sim_preview"
    out.mkdir(exist_ok=True)
    studio = VirtualStudio()
    cv2.imwrite(str(out / "overview.png"), studio.overview())
    cv2.imwrite(str(out / "robot-view-before.png"), studio.frame)
    print("首を動かす前:", studio.analyze()["observation"])
    studio.set_neck(16, -7)
    cv2.imwrite(str(out / "robot-view-after.png"), studio.frame)
    print("首を右16度・上7度に動かした後:", studio.analyze()["observation"])
    print("書き出し先:", out)


if __name__ == "__main__":
    main()
