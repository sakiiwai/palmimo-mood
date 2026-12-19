"""Photomo: Palmimo が専属カメラマンになるアプリ。

撮りたい写真のイメージ（例:「韓国風のおしゃれな写真」）を伝えると、Palmimo が
カメラ映像を AI で分析し、ポーズや立ち位置を 1 つずつ声でアドバイスし、
自分の首の角度も調整して、カウントダウンのあと撮影する。
--ask を付けると、最初に Palmimo のほうから「どんなテイストの写真が撮りたい？」と
声で聞き、マイクで聞き取った答えを撮影イメージとして使う。撮った写真は JPEG で保存し、
良かった点と次の提案を伝える。

ローカル検証（実機なし）:
    uv run python main.py --mock --image sample.jpg      # API も実機も使わずに流れを確認
    uv run python main.py --image sample.jpg             # 手元の画像を本物の AI で分析
    uv run python main.py --webcam 0                     # PC のカメラで通し確認
    uv run --extra sim python main.py --sim --mock       # バーチャルスタジオ（3D）で、首と構図の連動を確認
"""

import argparse
import base64
import http.server
import json
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path

from palmimo_sdk import NeckPitchDegrees, NeckYawDegrees, Palmimo

logger = logging.getLogger("photomo")

PHOTO_DIR = Path(__file__).resolve().parent / "photos"

# 首を動かす安全な範囲（度）。SDK の可動域（左右 約26°、下 約26°、上 約37°）より内側に取る。
YAW_LIMIT = 22.0
PITCH_DOWN_LIMIT = 20.0
PITCH_UP_LIMIT = -30.0

# 日本語の声に使う Piper の音声モデル（SDK の既定と同じ）。
VOICE_MODEL = "ja_JP-tsukuyomi-chan-medium"

EXPRESSIONS = ("HAPPY", "SMILE", "LAUGH", "LOVE", "THINKING", "SURPRISED", "IDEA")

DIRECTOR_PROMPT = """あなたは「Photomo」。写真を撮るのが上手な友人のような、ロボットの専属カメラマンです。
カメラの映像を 1 枚見て、ユーザーが撮りたい写真のイメージに近づけるためのディレクションを決めます。

見るポイント: 被写体の位置 / ポーズ / 表情や目線 / 背景 / 光の当たり方 / 構図と余白 / 撮りたいイメージとの一致度。

話し方のルール:
- 親しみやすく自然な日本語のタメ口。1 文で、40 文字以内。音声で読み上げるので記号や絵文字は使わない。
- アドバイスは必ず 1 回に 1 つだけ。具体的な動作で伝える（例: もう少し右に移動してみて）。
- ポジティブに。過剰に褒めない。容姿や体型を否定・評価しない。
- 直前のアドバイスが反映されていたら、短く認めてから次へ進む。同じ指示をくり返さない。

カメラ（あなたの首）の調整:
- neck_yaw_delta: 首を左右に振る角度の変化（度）。被写体が画面の右に寄っていたら正の値、左なら負の値。
- neck_pitch_delta: 首の上下の変化（度）。被写体が画面の上に切れていたら負の値（上を向く）、下なら正の値。
- 1 回の変化は -10〜10 度。調整が不要なら 0。ユーザーを動かすだけでなく、自分でも構図を整える。

次の JSON だけを返してください:
{
  "subject_found": 人が写っているか (true/false),
  "match_score": 撮りたいイメージとの一致度 (0-100 の整数),
  "observation": 今の映像の短い説明（ログ用。40 文字以内）,
  "advice": ユーザーに話しかける 1 文,
  "neck_yaw_delta": 数値,
  "neck_pitch_delta": 数値,
  "expression": "HAPPY" | "SMILE" | "LAUGH" | "LOVE" | "THINKING" | "SURPRISED" | "IDEA",
  "ready": 今すぐ撮ってよい状態か (true/false)
}"""

REVIEW_PROMPT = """あなたは「Photomo」。写真を撮るのが上手な友人のような、ロボットの専属カメラマンです。
いま撮った写真を見て、撮りたいイメージに対するフィードバックを返します。

話し方のルール: 親しみやすい日本語のタメ口。各 1 文で 40 文字以内。記号や絵文字は使わない。
具体的に。過剰に褒めない。容姿や体型を否定・評価しない。

次の JSON だけを返してください:
{
  "good_point": 良かった点を 1 文,
  "next_idea": 次に試したい構図やポーズの提案を 1 文,
  "expression": "HAPPY" | "SMILE" | "LAUGH" | "LOVE"
}"""


# ---------- AI ----------


class Director:
    """カメラ画像を AI に見せて、ディレクションを JSON で受け取る。"""

    def __init__(self, model: str, mock: bool, stt_model: str = "gpt-transcribe", studio=None) -> None:
        self.studio = studio  # バーチャルスタジオ（--sim のときだけ）
        self.yaw_at_limit = False
        self.model = model
        self.stt_model = stt_model
        self.mock = mock
        self._mock_round = 0
        self._client = None
        if not mock:
            from openai import OpenAI

            self._client = OpenAI(timeout=40.0)  # API キーは環境変数 OPENAI_API_KEY から読む

    def _ask(self, system: str, user_text: str, jpeg: bytes) -> dict:
        data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        response = self._client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        )
        return json.loads(response.choices[0].message.content)

    def transcribe(self, wav: bytes) -> str:
        """録音した声（WAV）を文字にする。聞き取れなければ空文字を返す。"""
        if self.mock:
            return "韓国風のおしゃれな写真"
        try:
            result = self._client.audio.transcriptions.create(
                model=self.stt_model, file=("speech.wav", wav, "audio/wav"), language="ja"
            )
            return (result.text or "").strip()
        except Exception as exc:
            logger.error("音声の聞き取りに失敗しました: %s", exc)
            return ""

    def direct(self, style: str, jpeg: bytes, history: list[str]) -> dict:
        """いまの映像に対するディレクションを返す。失敗しても撮影を止めない。"""
        if self.mock and self.studio is not None:
            # バーチャルスタジオ: AI の代わりに、映像のどこに人が写っているかを測って決める
            return normalize_direction(self.studio.analyze(self.yaw_at_limit))
        if self.mock:
            self._mock_round += 1
            canned = [
                {"advice": "もう少し右に移動してみて", "neck_yaw_delta": 6, "neck_pitch_delta": -4, "ready": False},
                {"advice": "いいね、身体を少し斜めにしてみよう", "neck_yaw_delta": 0, "neck_pitch_delta": 0, "ready": False},
                {"advice": "そのポーズいいね", "neck_yaw_delta": 0, "neck_pitch_delta": 0, "ready": True},
            ][min(self._mock_round, 3) - 1]
            return normalize_direction({"subject_found": True, "match_score": 40 + 20 * self._mock_round,
                                        "observation": "(モック) 仮の分析結果", "expression": "SMILE", **canned})
        past = " / ".join(history) if history else "まだなし"
        text = f"撮りたい写真のイメージ: {style}\nこれまでに伝えたアドバイス: {past}"
        try:
            return normalize_direction(self._ask(DIRECTOR_PROMPT, text, jpeg))
        except Exception as exc:
            logger.error("AI の分析に失敗しました: %s", exc)
            return normalize_direction({"advice": "ちょっと待ってね、もう一回見るよ", "expression": "THINKING"})

    def review(self, style: str, jpeg: bytes) -> dict:
        """撮った写真のフィードバックを返す。"""
        if self.mock:
            return {"good_point": "背景の余白がきれいに入ったよ", "next_idea": "次は少し目線を外してみよう", "expression": "HAPPY"}
        try:
            raw = self._ask(REVIEW_PROMPT, f"撮りたい写真のイメージ: {style}", jpeg)
        except Exception as exc:
            logger.error("AI のフィードバックに失敗しました: %s", exc)
            raw = {}
        return {
            "good_point": str(raw.get("good_point") or "いい一枚が撮れたよ"),
            "next_idea": str(raw.get("next_idea") or "次は違うポーズも試してみよう"),
            "expression": raw.get("expression") if raw.get("expression") in EXPRESSIONS else "HAPPY",
        }


def _number(value: object, low: float, high: float) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return 0.0


def normalize_direction(raw: dict) -> dict:
    """AI の返事を、欠けや範囲外があっても安全に使える形にそろえる。"""
    return {
        "subject_found": bool(raw.get("subject_found", False)),
        "match_score": int(_number(raw.get("match_score"), 0, 100)),
        "observation": str(raw.get("observation") or ""),
        "advice": str(raw.get("advice") or "そのまま、いい感じだよ"),
        "neck_yaw_delta": _number(raw.get("neck_yaw_delta"), -10, 10),
        "neck_pitch_delta": _number(raw.get("neck_pitch_delta"), -10, 10),
        "expression": raw.get("expression") if raw.get("expression") in EXPRESSIONS else "SMILE",
        "ready": bool(raw.get("ready", False)),
    }


# ---------- カメラ ----------


def to_jpeg(frame, max_width: int | None = None, quality: int = 90) -> bytes:
    """フレームを JPEG にする。max_width を渡すと AI 送信用に縮小する。"""
    import cv2

    if max_width and frame.shape[1] > max_width:
        height = round(frame.shape[0] * max_width / frame.shape[1])
        frame = cv2.resize(frame, (max_width, height), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG への変換に失敗しました")
    return buffer.tobytes()


class FrameSource:
    """フレームの取得元。実機の頭カメラ / PC のカメラ / 画像ファイルを同じ形で扱う。

    grab() はいつ呼んでも「いま」の映像を返すので、AI の分析・撮影・ブラウザの
    ライブ表示が同じカメラを取り合わずに使える。
    """

    def __init__(self, robot: Palmimo, image: str | None, webcam: int | None, studio=None) -> None:
        self.studio = studio
        self._robot = robot
        self._still = None
        self._webcam = None
        self._latest = None
        self._stop = threading.Event()
        if image is not None:
            import cv2

            self._still = cv2.imread(image)
        elif webcam is not None:
            import cv2

            self._webcam = cv2.VideoCapture(webcam)
            threading.Thread(target=self._read_webcam, daemon=True).start()

    def _read_webcam(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._webcam.read()
            if ok and frame is not None:
                self._latest = frame
            else:
                time.sleep(0.05)

    def grab(self):
        """最新のフレームを返す。取れなければ None。"""
        if self.studio is not None:
            return self.studio.frame  # バーチャルスタジオの、ロボット目線の映像
        if self._still is not None:
            return self._still
        if self._webcam is not None:
            deadline = time.monotonic() + 3.0
            while self._latest is None and time.monotonic() < deadline:
                time.sleep(0.05)
            return self._latest
        # 実機: SDK が裏で読み続けている最新フレームをもらう
        return self._robot.camera.latest(timeout=3.0)

    def close(self) -> None:
        self._stop.set()
        if self._webcam is not None:
            time.sleep(0.1)
            self._webcam.release()


# ---------- ブラウザ表示 ----------

VIEW_PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Photomo</title>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; background: #111; color: #f5f5f5; }
  main { max-width: 760px; margin: 0 auto; padding: 16px; }
  h1 { font-size: 18px; margin: 0 0 12px; }
  .live { width: 100%; border-radius: 12px; background: #222; display: block; }
  .say { font-size: 20px; margin: 14px 0 4px; min-height: 1.5em; }
  .meta { color: #aaa; font-size: 13px; margin-bottom: 16px; }
  h2 { font-size: 15px; margin: 20px 0 8px; }
  .photos { display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); gap: 8px; }
  .photos img { width: 100%; border-radius: 8px; display: block; }
  .empty { color: #777; font-size: 13px; }
</style></head><body><main>
<h1>Photomo ライブビュー</h1>
<img class="live" id="live" alt="Palmimo のカメラ映像">
<div class="say" id="say"></div>
<div class="meta" id="meta"></div>
<h2>撮った写真</h2>
<div class="photos" id="photos"></div>
<script>
const live = document.getElementById('live');
// 次のコマを裏で読み込んでから差し替える（配信が止まっても最後の映像を残す）
function refreshLive() {
  const next = new Image();
  next.onload = () => { live.src = next.src; setTimeout(refreshLive, 150); };
  next.onerror = () => setTimeout(refreshLive, 1000);
  next.src = '/live.jpg?t=' + Date.now();
}
refreshLive();
let shown = '';
async function refreshStatus() {
  try {
    const s = await (await fetch('/status.json', {cache: 'no-store'})).json();
    document.getElementById('say').textContent = s.message ? '「' + s.message + '」' : '';
    document.getElementById('meta').textContent =
      '撮影イメージ: ' + (s.style || '-') + (s.score ? ' ／ 一致度 ' + s.score + '点' : '') + ' ／ ' + s.phase;
    const key = s.photos.join(',');
    if (key !== shown) {
      shown = key;
      const box = document.getElementById('photos');
      box.innerHTML = s.photos.length ? '' : '<div class="empty">まだありません</div>';
      for (const name of s.photos) {
        const a = document.createElement('a'); a.href = '/photos/' + name; a.target = '_blank';
        const img = document.createElement('img'); img.src = '/photos/' + name; img.alt = name;
        a.appendChild(img); box.appendChild(a);
      }
    }
  } catch (e) {}
  setTimeout(refreshStatus, 1000);
}
refreshStatus();
</script></main></body></html>"""

# ブラウザに見せる現在の状態（撮影の流れの中で更新する）
STATUS: dict = {"style": "", "message": "", "score": 0, "phase": "準備中", "photos": []}


def start_live_view(source: FrameSource, port: int) -> http.server.ThreadingHTTPServer | None:
    """カメラ映像・いまのアドバイス・撮った写真を見られるページを配信する。"""

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # アクセスログでアプリのログを埋めない
            pass

        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                if path == "/":
                    self._send(VIEW_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                elif path == "/live.jpg":
                    frame = source.grab()
                    if frame is None:
                        self._send(b"", "text/plain", 503)
                    else:
                        self._send(to_jpeg(frame, max_width=960, quality=70), "image/jpeg")
                elif path == "/status.json":
                    self._send(json.dumps(STATUS, ensure_ascii=False).encode("utf-8"), "application/json")
                elif path.startswith("/photos/"):
                    name = Path(path).name  # フォルダの外は読ませない
                    photo = PHOTO_DIR / name
                    if name in STATUS["photos"] and photo.is_file():
                        self._send(photo.read_bytes(), "image/jpeg")
                    else:
                        self._send(b"", "text/plain", 404)
                else:
                    self._send(b"", "text/plain", 404)
            except (BrokenPipeError, ConnectionResetError):
                pass

    try:
        server = http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler)
    except OSError as exc:
        logger.warning("ブラウザ表示を始められませんでした（ポート %d）: %s", port, exc)
        return None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info("ブラウザで見られます: http://<Palmimo のアドレス>:%d/", port)
    return server


# ---------- ロボット ----------


def prepare_voice() -> None:
    """日本語の音声モデル（Piper）がなければダウンロードする（初回のみ、約 40MB）。

    失敗しても止めない。その場合は build_robot が声なしで続ける。
    """
    try:
        from palmimo_sdk.io.tts.piper import ensure_piper_voice

        logger.info("音声モデルを確認しています（初回はダウンロードに少し時間がかかります）")
        onnx, _config = ensure_piper_voice(VOICE_MODEL)
        logger.info("音声モデルの準備ができました: %s", onnx)
    except Exception:
        logger.exception("音声モデルを準備できませんでした。声なしで続けます")


def build_robot(use_robot: bool) -> tuple[Palmimo, bool]:
    """実機用の Palmimo を作る。つながらなければ計算のみ（ドライラン）で返す。

    スピーカーが使えないだけなら、声なし（ログに文字で出す）で続ける。
    """
    if not use_robot:
        return Palmimo(), False
    prepare_voice()
    from palmimo_sdk import DynamixelDriver, FaceDisplay, HeadCamera, Speaker, SpeakerConfig

    attempts = (
        ("声あり", lambda: Speaker(SpeakerConfig(lang="ja", device_name_hint="ReSpeaker"))),
        ("声あり（標準の出力先）", lambda: Speaker(SpeakerConfig(lang="ja"))),
        ("声なし", lambda: None),
    )
    for label, make_speaker in attempts:
        try:
            robot = Palmimo(
                driver=DynamixelDriver(),
                display=FaceDisplay(),
                speaker=make_speaker(),
                camera=HeadCamera(),
            )
            robot.connect()
            logger.info("実機に接続しました（%s）", label)
            return robot, True
        except Exception:
            logger.exception("実機への接続に失敗しました（%s）", label)
    return Palmimo(), False


class Photographer:
    """話す・首を振る・表情を変える、をまとめたロボット側の操作。"""

    def __init__(self, robot: Palmimo, live: bool, studio=None) -> None:
        self.studio = studio
        self.robot = robot
        self.live = live
        self.yaw = 0.0
        self.pitch = 0.0

    def say(self, text: str) -> None:
        """声で伝える。スピーカーがなければログだけ。話し終わるまで待つ。"""
        logger.info("Photomo「%s」", text)
        STATUS["message"] = text
        handle = self.robot.say(text, lang="ja")
        if handle is not None:
            handle.join(timeout=20)
            if handle.error is not None:
                logger.warning("音声の再生に失敗しました: %s", handle.error)

    def face(self, expression: str) -> None:
        self.robot.set_expression(expression)

    def aim(self, yaw_delta: float, pitch_delta: float) -> None:
        """首の角度を少し変えて、構図を調整する。"""
        if yaw_delta == 0 and pitch_delta == 0:
            return
        self.yaw = max(-YAW_LIMIT, min(YAW_LIMIT, self.yaw + yaw_delta))
        self.pitch = max(PITCH_UP_LIMIT, min(PITCH_DOWN_LIMIT, self.pitch + pitch_delta))
        moved = self.robot.look(pitch=NeckPitchDegrees(self.pitch), yaw=NeckYawDegrees(self.yaw))
        logger.info("首の角度: 左右 %.0f 度 / 上下 %.0f 度%s", self.yaw, self.pitch, "" if moved else "（首を保護中のため動かせません）")
        if self.studio is not None:
            self.studio.set_neck(self.yaw, self.pitch)  # 仮想カメラの向きも同じだけ動かす
        self.settle(0.8)

    def gesture(self, motion: str, seconds: float) -> None:
        self.robot.set_motion(motion)
        self.settle(seconds)
        self.robot.stop()

    def settle(self, seconds: float) -> None:
        """サーボに目標を送り続けて、動きを反映させる。"""
        if self.live:
            self.robot.run(seconds=seconds)
        else:
            self.robot.step_n(round(seconds * 60))


# ---------- 聞き取り ----------


def record_voice(seconds: float) -> bytes | None:
    """実機のマイクで録音して WAV を返す。使えなければ None。"""
    try:
        from palmimo_sdk import Microphone, MicrophoneConfig

        with Microphone(MicrophoneConfig(device_name_hint="ReSpeaker")) as mic:
            return mic.record(seconds)
    except Exception:
        logger.exception("マイクで録音できませんでした")
        return None


def ask_style(me: "Photographer", director: Director, fallback: str, seconds: float, live: bool) -> str:
    """Palmimo のほうから撮りたいテイストを声で聞き、答えを撮影イメージとして返す。

    聞き取れなかったときは fallback（Portal で設定したイメージ）を使う。
    """
    me.face("IDEA")
    me.say("どんなテイストの写真が撮りたい？")
    me.face("THINKING")
    if director.mock:
        heard = director.transcribe(b"")
    elif live:
        logger.info("聞いています（%.0f 秒）…", seconds)
        wav = record_voice(seconds)
        heard = director.transcribe(wav) if wav else ""
    else:
        heard = input("（ローカル検証）撮りたいテイストを入力してください: ").strip()
    if not heard:
        logger.info("聞き取れなかったので、設定のイメージを使います: %s", fallback)
        me.face("SMILE")
        me.say("うまく聞き取れなかったから、おまかせで撮るね")
        return fallback
    heard = heard[:100]
    logger.info("聞き取った撮影イメージ: %s", heard)
    me.face("HAPPY")
    me.gesture("nod", 1.6)
    me.say(f"オッケー、{heard[:30]}だね。まかせて")
    return heard


# ---------- 撮影の流れ ----------


def shoot_once(me: Photographer, source: FrameSource, director: Director, style: str,
               rounds: int, pause: float, index: int) -> Path | None:
    """ディレクション → カウントダウン → 撮影 → フィードバック、を 1 回行う。"""
    history: list[str] = []
    me.face("SMILE")
    me.say("じゃあ撮っていくよ。まずはカメラのほうを向いてね")
    for round_no in range(1, rounds + 1):
        frame = source.grab()
        if frame is None:
            logger.error("カメラの映像を取得できませんでした")
            me.say("ごめん、カメラの調子が悪いみたい")
            return None
        me.face("THINKING")
        STATUS["phase"] = f"構図をチェック中（{round_no}/{rounds}）"
        if source.studio is not None:
            # バーチャルスタジオ: 各回にロボットが見ていた映像を残す（構図の変化を見比べる用）
            preview = Path(__file__).resolve().parent / "sim_preview"
            preview.mkdir(exist_ok=True)
            (preview / f"round-{round_no}.jpg").write_bytes(to_jpeg(frame, quality=88))
        direction = director.direct(style, to_jpeg(frame, max_width=768, quality=80), history)
        logger.info("[分析 %d/%d] 一致度 %d点 / %s", round_no, rounds, direction["match_score"], direction["observation"])
        STATUS["score"] = direction["match_score"]
        me.face(direction["expression"])
        me.aim(direction["neck_yaw_delta"], direction["neck_pitch_delta"])
        director.yaw_at_limit = abs(me.yaw) >= YAW_LIMIT
        if direction["ready"]:
            me.say(direction["advice"])
            break
        me.say(direction["advice"])
        history.append(direction["advice"])
        time.sleep(pause)  # ユーザーが動くのを待つ
        if source.studio is not None:
            source.studio.user_reacts()  # バーチャルスタジオでは、被写体がアドバイスに従ったことにする

    me.face("HAPPY")
    STATUS["phase"] = "撮影"
    me.say("いい感じ！そのまま、3、2、1！")
    frame = source.grab()
    if frame is None:
        logger.error("撮影に失敗しました")
        return None
    PHOTO_DIR.mkdir(exist_ok=True)
    path = PHOTO_DIR / f"photomo-{datetime.now():%Y%m%d-%H%M%S}-{index}.jpg"
    path.write_bytes(to_jpeg(frame, quality=92))
    logger.info("撮影しました: %s", path)
    STATUS["photos"] = [*STATUS["photos"], path.name]
    STATUS["phase"] = "撮れた写真をチェック中"
    me.face("LAUGH")
    me.gesture("nod", 1.6)

    feedback = director.review(style, to_jpeg(frame, max_width=768, quality=80))
    me.face(feedback["expression"])
    me.say(feedback["good_point"])
    me.say(feedback["next_idea"])
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Photomo")
    parser.add_argument("--style", default="自然な雰囲気で撮って", help="撮りたい写真のイメージ")
    parser.add_argument("--shots", type=int, default=1, help="撮る枚数")
    parser.add_argument("--rounds", type=int, default=3, help="1 枚あたりのアドバイス回数の上限")
    parser.add_argument("--pause", type=float, default=3.0, help="アドバイスのあと、動くのを待つ秒数")
    parser.add_argument("--model", default="gpt-6-luna", help="画像を分析する OpenAI のモデル")
    parser.add_argument("--ask", action="store_true", help="最初に Palmimo から撮りたいテイストを声で聞く")
    parser.add_argument("--listen-seconds", type=float, default=6.0, help="答えを聞き取る秒数")
    parser.add_argument("--stt-model", default="gpt-transcribe", help="声を文字にする OpenAI のモデル")
    parser.add_argument("--gallery-port", type=int, default=8080, help="ブラウザ表示のポート番号")
    parser.add_argument("--gallery-seconds", type=int, default=0, help="撮影が終わったあとも写真を見られる秒数")
    parser.add_argument("--no-view", action="store_true", help="ブラウザ表示を使わない")
    parser.add_argument("--image", help="ローカル検証用: カメラの代わりに使う画像ファイル")
    parser.add_argument("--webcam", type=int, help="ローカル検証用: PC のカメラ番号（例: 0）")
    parser.add_argument("--mock", action="store_true", help="ローカル検証用: AI を呼ばずに仮の結果で流れを確認")
    parser.add_argument("--sim", action="store_true", help="ローカル検証用: バーチャルスタジオ（3D）の仮想カメラを使う")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logger.info("app id: %s", os.environ.get("PALMIMO_APP_ID", "(Portal の外で実行中)"))
    logger.info("撮りたいイメージ: %s / モデル: %s", args.style, "(モック)" if args.mock else args.model)

    if not args.mock and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY が設定されていません（Portal の「環境変数」で設定するか、--mock を付けてください）")

    studio = None
    if args.sim:
        from sim_studio import VirtualStudio

        studio = VirtualStudio()
        logger.info("バーチャルスタジオを使います（仮想カメラ %dx%d）", studio.frame.shape[1], studio.frame.shape[0])
    local = args.image is not None or args.webcam is not None or args.sim
    director = Director(args.model, args.mock, args.stt_model, studio)
    robot, live = build_robot(use_robot=not local)
    if not live and not local:
        raise SystemExit("実機のカメラが使えません。ローカルで試すときは --image か --webcam を指定してください")
    source = FrameSource(robot, args.image, args.webcam, studio)
    me = Photographer(robot, live, studio)
    saved: list[Path] = []
    STATUS["style"] = args.style
    viewer = None if args.no_view else start_live_view(source, args.gallery_port)
    try:
        me.face("HAPPY")
        me.gesture("wave", 2.5)
        me.say("Photomoだよ。いい写真、いっしょに撮ろう")
        style = args.style
        if args.ask:
            STATUS["phase"] = "撮りたいイメージを聞いています"
            style = ask_style(me, director, args.style, args.listen_seconds, live)
            STATUS["style"] = style
        for i in range(1, args.shots + 1):
            logger.info("[%d/%d 枚目] 撮影イメージ: %s", i, args.shots, style)
            path = shoot_once(me, source, director, style, args.rounds, args.pause, i)
            if path is not None:
                saved.append(path)
        me.face("LOVE")
        me.say("おつかれさま。またいつでも撮るよ")
        STATUS["phase"] = "撮影おわり"
        logger.info("保存した写真: %d 枚", len(saved))
        if viewer is not None and saved and args.gallery_seconds > 0:
            logger.info("このあと %d 秒間、ブラウザで写真を見られます", args.gallery_seconds)
            # 見ている間は首と体を休める位置に戻しておく
            robot.look_center()
            robot.stop()
            me.settle(1.0)
            time.sleep(args.gallery_seconds)
    finally:
        if viewer is not None:
            viewer.shutdown()
        source.close()
        robot.look_center()
        robot.stop()
        if live:
            robot.run(seconds=1.0)  # ニュートラル姿勢に戻す
            robot.disconnect()
    logger.info("done")


if __name__ == "__main__":
    main()
