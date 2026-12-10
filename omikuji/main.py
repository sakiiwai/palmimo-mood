"""Palmimo おみくじ: 起動すると Palmimo がおみくじを引き、結果を表情と動きで伝えるアプリ。

流れ: 考え中の顔でガラガラ振る（ため） → ひらめく → 結果の表情とジェスチャー。
結果と一言メッセージは Portal のログにも出る。

歩行は使わず、その場のジェスチャーだけ（共有テーブルでも安全）。
実機がつながっていない PC では、自動でドライラン（計算のみ）になる。
"""

import argparse
import logging
import os
import random
import time
from importlib.metadata import version

from palmimo_sdk import Palmimo

logger = logging.getLogger("palmimo_omikuji")

# 結果ごとの台本: 出やすさ(weight)・表情・動き [(モーション名, 秒数), ...]
FORTUNES: dict[str, dict] = {
    "daikichi": {
        "label": "大吉",
        "weight": 20,
        "expression": "LAUGH",
        "routine": [("clap", 3.0), ("dance", 3.0), ("idle", 0.5)],
    },
    "chukichi": {
        "label": "中吉",
        "weight": 25,
        "expression": "HAPPY",
        "routine": [("wave_both", 3.0), ("nod", 2.0), ("idle", 0.5)],
    },
    "shokichi": {
        "label": "小吉",
        "weight": 20,
        "expression": "SMILE",
        "routine": [("wave", 2.5), ("idle", 0.5)],
    },
    "kichi": {
        "label": "吉",
        "weight": 15,
        "expression": "SMILE",
        "routine": [("nod", 2.0), ("idle", 0.5)],
    },
    "suekichi": {
        "label": "末吉",
        "weight": 12,
        "expression": "THINKING",
        "routine": [("tilt", 3.0), ("nod", 2.0), ("idle", 0.5)],
    },
    "kyo": {
        "label": "凶",
        "weight": 8,
        "expression": "SAD",
        "routine": [("head_shake", 2.0), ("idle", 1.0)],
    },
}

# 運勢の種類 × 結果ごとの一言
MESSAGES: dict[str, dict[str, str]] = {
    "general": {
        "daikichi": "最高の一日。思いついたことは全部やってみよう。",
        "chukichi": "いい流れ。迷ったら動くほうを選ぼう。",
        "shokichi": "小さな幸せが見つかる日。足元を見てみて。",
        "kichi": "いつも通りがいちばん。丁寧にいこう。",
        "suekichi": "あせらなくて大丈夫。あとから良くなる。",
        "kyo": "今日は無理しない日。お茶でも飲もう。",
    },
    "work": {
        "daikichi": "大きな提案が通る。遠慮せずに出そう。",
        "chukichi": "いい相談相手が現れる。声をかけてみて。",
        "shokichi": "小さな改善が大きく効く。まず 1 つ直そう。",
        "kichi": "コツコツが実を結ぶ。今日のぶんをやりきろう。",
        "suekichi": "仕込みの時期。準備したぶんだけ後で効く。",
        "kyo": "保存はこまめに。締切は早めに確認しよう。",
    },
    "love": {
        "daikichi": "気持ちがまっすぐ届く日。素直に伝えよう。",
        "chukichi": "笑顔が幸運を呼ぶ。まずはあいさつから。",
        "shokichi": "さりげない一言が効く。ありがとうを言おう。",
        "kichi": "聞き上手になると良い日。",
        "suekichi": "急がば回れ。ゆっくり距離をちぢめよう。",
        "kyo": "今日は自分を大切にする日。",
    },
    "health": {
        "daikichi": "元気いっぱい。体を動かすとさらに良し。",
        "chukichi": "調子は上向き。よく食べてよく笑おう。",
        "shokichi": "深呼吸を 3 回。それだけで整う。",
        "kichi": "早寝早起きが吉。",
        "suekichi": "ストレッチをしよう。肩が喜ぶ。",
        "kyo": "今日は早く寝よう。あしたは良くなる。",
    },
}

TOPIC_LABELS = {"general": "総合運", "work": "仕事運", "love": "恋愛運", "health": "健康運"}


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


def act(robot: Palmimo, routine: list[tuple[str, float]], live: bool) -> None:
    """動きの台本を再生する。ドライランでは計算だけ行う。"""
    if live:
        robot.play_realtime(routine)
    else:
        sum(1 for _ in robot.play(routine))


def draw(fortune: str) -> str:
    """おみくじを 1 本引く。fortune が random 以外ならその結果に固定する。"""
    if fortune != "random":
        return fortune
    keys = list(FORTUNES)
    return random.choices(keys, weights=[FORTUNES[k]["weight"] for k in keys])[0]


def tell(robot: Palmimo, topic: str, fortune: str, live: bool) -> None:
    """おみくじを 1 回引いて、結果を演じる。"""
    # 1. ため: 考え中の顔で、箱をガラガラ振るように体をゆらす
    logger.info("%sを占います。ガラガラ…", TOPIC_LABELS[topic])
    robot.set_expression("THINKING")
    act(robot, [("dance", 3.0), ("look_around", 2.0), ("idle", 0.3)], live)

    # 2. ひらめく
    result = draw(fortune)
    robot.set_expression("IDEA")
    act(robot, [("idle", 0.8)], live)

    # 3. 結果の発表
    script = FORTUNES[result]
    logger.info("結果: 【%s】 %s", script["label"], MESSAGES[topic][result])
    robot.set_expression(script["expression"])
    act(robot, script["routine"], live)

    # 4. 凶のときは、最後にはげます
    if result == "kyo":
        logger.info("でも大丈夫。Palmimo がついてるよ。")
        robot.set_expression("HEART")
        act(robot, [("bow", 2.5), ("wave", 2.5), ("idle", 0.5)], live)


def main() -> None:
    parser = argparse.ArgumentParser(description="Palmimo Omikuji")
    parser.add_argument("--topic", default="general", choices=list(MESSAGES))
    parser.add_argument("--fortune", default="random", choices=["random", *FORTUNES])
    parser.add_argument("--draws", type=int, default=1)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("app id: %s", os.environ.get("PALMIMO_APP_ID", "(Portal の外で実行中)"))
    logger.info("palmimo-sdk: %s", version("palmimo-sdk"))

    robot, live = build_robot()
    try:
        for i in range(1, args.draws + 1):
            logger.info("[%d/%d] おみくじを引きます", i, args.draws)
            tell(robot, args.topic, args.fortune, live)
            if live:
                time.sleep(1.0)
        robot.set_expression("HAPPY", hold_ms=2000)
    finally:
        robot.stop()
        if live:
            robot.run(seconds=1.0)  # ニュートラル姿勢に戻す
            robot.disconnect()
    logger.info("done")


if __name__ == "__main__":
    main()
