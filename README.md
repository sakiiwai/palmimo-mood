# palmimo-mood

Palmimo DevKit 用のアプリ集です。アプリごとにフォルダを分けています。
Palmimo Portal で入れるときは、GitHub URL にこのリポジトリ、ブランチに `main`、
サブディレクトリに下のフォルダ名を指定します。

| フォルダ | アプリ | 内容 |
|---|---|---|
| `photomo/` | photomo | 専属カメラマンロボット。撮りたい写真のイメージを伝えると、AI がカメラ映像を見てポーズを声でアドバイスし、首の角度を調整して撮影します。OpenAI の API キーが必要です。 |
| `omikuji/` | omikuji | Palmimo がおみくじを引き、結果を表情と動きで伝えます。 |
| `mood/` | mood | 選んだ気分を、表情とジェスチャーで演じます。 |

各フォルダで `uv run python main.py` を実行すると、実機なしでもドライランで動きます
（photomo は `--mock --image 画像ファイル` を付けてください）。

photomo はバーチャルスタジオ（3D の部屋と人のマネキン）でも試せます。首を動かすと
仮想カメラの構図が実際に変わります。`photomo/` で次を実行してください。

    uv run --extra sim python main.py --sim --mock

