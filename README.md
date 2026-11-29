# kandinsky-imagesr

[`kandinskylab/Kandinsky-ImageSR-2.0-GGUF`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF)（`Q8_0`）をローカル GPU で動かすための CLI ラッパーと、ブラウザ比較用 Web デモ。

## 特徴

- `uv sync` 一発で Python 3.12 + PyTorch (CUDA 12.8) + `kandinsky-image-sr[gguf]` 環境を構築
- 空き VRAM が 7.5 GiB 未満のときは自動で `enable_model_cpu_offload()` に切り替え（`llama-server` や Whisper が常駐している 12GB GPU でも OOM せず同居可能）
- 1 つの GGUF ファイルで `×1`（高画質化）・`×2`・`×4` に対応、プロンプト不要
- FastAPI + 単一 HTML の Web デモで、**Split（仕切り比較）**・**Loupe（虫眼鏡 ×2 拡大）**・**Hold（長押し切替）**・**最大 1600% パン＆ズーム** に対応

## セットアップ

```sh
uv sync
```

初回実行時に Hugging Face から `Kandinsky-ImageSR-2.0-x1-Q8_0.gguf`（約 4.0 GB）と FLUX.1-schnell VAE が自動ダウンロードされる。

## CLI

```sh
./bin/kandinsky-sr input.png -s 2 -c 4 -o output.png
```

- `-s, --scale`: `1`（高画質化のみ）, `2`（既定）, `4`
- `-c, --creativity`: `0` 〜 `8`（既定 `4`）
- `--device`: 既定 `cuda`

## Web デモ

```sh
./bin/kandinsky-sr-demo
```

既定で `http://127.0.0.1:8765` で起動する（`--host` / `--port` / `--no-preload` 指定可）。
画像をドラッグ＆ドロップ（または `Ctrl+V` 貼り付け）してアップスケールを実行し、Before / After を拡大比較できる。

## 実測例（RTX 4070 / VRAM 12GB・空き約 6.5GB）

| 入力 | 出力 | 倍率 | Creativity | 時間 |
| --- | --- | --- | --- | --- |
| 256×256 | 512×512 | ×2 | 4 | 3.13 秒（読み込み 1.72 秒） |
| 256×256 | 1024×1024 | ×4 | 4 | 3.51 秒 |

## ライセンス

コードは MIT License。モデル重みは [`kandinskylab/Kandinsky-ImageSR-2.0-GGUF`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF) のライセンスに従う。
