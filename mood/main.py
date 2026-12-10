"""Palmimo Mood: 選んだ「気分」を、表情とジェスチャーで演じるアプリ。

Portal のパラメータで気分（mood）を選んで起動すると、Palmimo がその気分を
顔の表情と体の動きで表現する。`show` を選ぶと全部の気分を順番に演じる。

歩行は使わず、その場のジェスチャーだけで構成している（共有テーブルでも安全）。
実機がつながっていない PC では、自動でドライラン（計算のみ）になる。
"""

import argparse
import logging
import os
import time
from importlib.metadata import version

from palmimo_sdk import Palmimo

logger = logging.getLogger("palmimo_mood")

# 気分ごとの台本: 表情 → [(モーション名, 秒数), ...]
# モーション名は palmimo_sdk の文字列エイリアス。"idle" はその場で静止。
MOODS: dict[str, dict] = {
    "happy": {
        "label": "うれしい",
        "expression": "HAPPY",
        "routine": [("wave", 2.5), ("idle", 0.5), ("dance", 3.0), ("idle", 0.5)],
    },
    "love": {
        "label": "だいすき",
        "expression": "LOVE",
        "routine": [("wave_both", 3.0), ("idle", 0.5), ("nod", 2.0), ("idle", 0.5)],
    },
    "thanks": {
        "label": "ありがとう",
        "expression": "SMILE",
        "routine": [("bow", 2.5), ("idle", 0.5), ("nod", 2.0), ("idle", 0.5)],
    },
    "excited": {
        "label": "やったー",
        "expression": "LAUGH",
        "routine": [("clap", 3.0), ("idle", 0.5), ("dance", 3.0), ("idle", 0.5)],
    },
    "thinking": {
        "label": "うーん",
        "expression": "THINKING",
        "routine": [("tilt", 3.0), ("idle", 0.5), ("look_around", 3.0), ("idle", 0.5)],
    },
    "sad": {
        "label": "かなしい",
        "expression": "SAD",
        "routine": [("head_shake", 2.0), ("idle", 1.5)],
    },
    "sleepy": {
        "label": "ねむい",
        "expression": "SLEEPY",
        "routine": [("stretch", 3.5), ("idle", 1.0)],
    },
}

SHOW_ORDER = ["happy", "thanks", "thinking", "excited", "love", "sleepy"]


def build_robot() -> tuple[Palmimo, bool]:
    """実機用の Palmimo を作る。ハードウェアがなければドライラン用を返す。

    戻り値は (robot, 実機かどうか)。
    """
    try:
        from palmimo_sdk import DynamixelDriver, FaceDisplay

        robot = Palmimo(driver=DynamixelDriver(), display=FaceDisplay())
        robot.connect()
        return robot, True
    except Exception as exc:  # サーボや顔ディスプレイが見つからない PC など
        logger.warning("実機に接続できないため、ドライランで動かします: %s", exc)
        return Palmimo(), False


def perform(robot: Palmimo, mood: str, live: bool) -> None:
    """1 つの気分を演じる。"""
    script = MOODS[mood]
    logger.info("気分: %s（%s） 表情=%s", mood, script["label"], script["expression"])
    robot.set_expression(script["expression"])
    for motion, seconds in script["routine"]:
        logger.info("  動き: %s (%.1f 秒)", motion, seconds)
    if live:
        robot.play_realtime(script["routine"])
    else:
        # ドライラン: 計算だけ行い、待ち時間は取らない。
        frames = sum(1 for _ in robot.play(script["routine"]))
        logger.info("  ドライラン: %d フレームを計算しました", frames)


def main() -> None:
    parser = argparse.ArgumentParser(description="Palmimo Mood")
    parser.add_argument("--mood", default="show", choices=["show", *MOODS])
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("app id: %s", os.environ.get("PALMIMO_APP_ID", "(Portal の外で実行中)"))
    logger.info("palmimo-sdk: %s", version("palmimo-sdk"))

    moods = SHOW_ORDER if args.mood == "show" else [args.mood]
    robot, live = build_robot()
    try:
        for i in range(1, args.repeat + 1):
            logger.info("[%d/%d] スタート", i, args.repeat)
            for mood in moods:
                perform(robot, mood, live)
                if live:
                    time.sleep(0.5)
        robot.set_expression("HAPPY", hold_ms=2000)
    finally:
        robot.stop()
        if live:
            robot.run(seconds=1.0)  # ニュートラル姿勢に戻す
            robot.disconnect()
    logger.info("done")


if __name__ == "__main__":
    main()
