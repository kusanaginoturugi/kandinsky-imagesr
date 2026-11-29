# 作業計画・記録・引き継ぎメモ

## 作業計画

- `kandinskylab/Kandinsky-ImageSR-2.0-GGUF` は Diffusion Transformer であり `llama-server` 非対応のため、専用の `uv` ベース CLI とローカル Web デモを構築する。
- 既存の `llama-server` / Whisper が VRAM を約 5GB 使用している RTX 4070（12GB）上で、サービスを止めずに同居実行できるようにする。

## 作業記録（2026-11-29）

- `pyproject.toml` を作成し、`uv sync` で Python 3.12 + `torch==2.11.0+cu128` + `kandinsky-image-sr==1.1.1` + `gguf==0.19.0` + `fastapi` + `uvicorn` を導入。
- 初回テスト（256×256 → 512×512）で VAE デコード時に CUDA OOM が発生（空き VRAM 約 6.5 GiB に対し約 6.8 GiB 要求）。
- `upscale.py` に `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`、`vae.enable_tiling()`、および空き VRAM 7.5 GiB 未満時の自動 `enable_model_cpu_offload()` を追加し、読み込み 1.72s / 推論 3.13s で完走を確認。
- `server.py` と `static/index.html` で比較用 Web デモを実装し、`http://127.0.0.1:8765` で `/api/status` と `/api/upscale`（3.39s）の疎通を確認。
- GitHub 公開に向けて `bin/kandinsky-sr` と `bin/kandinsky-sr-demo` のパスをスクリプト位置基準の相対解決へ変更。

## 引き継ぎ情報

- `local-llm-video` 第8弾（`episodes/ep08/`）の検証・実測スライド生成にもこのリポジトリの `upscale.py` を参照している。
- 大きな入力画像（2K 以上）を扱う場合、`KandinskyImageSRPipeline.__call__` の `tile_size` / `overlap` オプションを CLI・Web フォームに露出するとさらに扱いやすくなる。
