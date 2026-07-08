# Krea2 LoRA Factory

Krea2 (Krea-2-Raw DiT) 用のLoRA学習をブラウザGUIから行えるツールです。[musubi-tuner](https://github.com/kohya-ss/musubi-tuner) を学習バックエンドとして使用し、Gemma-4によるキャプション自動生成にも対応しています。

A browser-based GUI for training LoRAs on the Krea2 (Krea-2-Raw DiT) model, powered by [musubi-tuner](https://github.com/kohya-ss/musubi-tuner). Includes automatic image captioning via Gemma-4.

## 動作環境 / Requirements

- Windows（`tkinter`によるネイティブフォルダ選択・`.bat`起動を使用するため、現状Windows専用です）
- Python 3.10（`py -3.10` ランチャーが必要）
- Git
- NVIDIA GPU 推奨（VRAM 8GB以上推奨。CPUのみでも動作しますが非常に低速です）
- Git for Windows（プッシュ時の認証にGit Credential Managerを使用）

---

- Windows only (uses `tkinter` native folder dialogs and a `.bat` launcher).
- Python 3.10 (via the `py -3.10` launcher).
- Git.
- An NVIDIA GPU is strongly recommended (8GB+ VRAM). CPU-only works but is very slow.

## セットアップ / Setup

### 1. モデルのダウンロード / Download the models

このリポジトリにはモデルの重み(数十GB)は含まれていません。以下からダウンロードし、任意のフォルダに配置してください（起動後、GUI上でパスを指定します）。

This repo does **not** bundle any model weights. Download them yourself and place them anywhere on disk — you'll point the GUI at the paths after launch.

| モデル / Model | 入手先 / Source | ファイル / File |
|---|---|---|
| Krea2 Raw DiT | [krea/Krea-2-Raw](https://huggingface.co/krea/Krea-2-Raw) | `raw.safetensors` |
| VAE | Comfy-Org Qwen-Image-Edit | `qwen_image_vae.safetensors` |
| テキストエンコーダー / Text encoder | Comfy-Org Qwen3-VL | `qwen3vl_4b_bf16.safetensors` |
| キャプショナー / Captioner (optional) | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | フォルダ一式 / full model folder |

学習は必ず **Raw** チェックポイントに対して行い、生成したLoRAをTurboモデルに適用してください。
Always train on the **Raw** checkpoint; apply the resulting LoRA to the Turbo checkpoint for inference.

Gemma-4はGoogleのゲート付きモデルです。事前に [huggingface.co](https://huggingface.co/google/gemma-4-E4B-it) でライセンスに同意し、一度だけ `huggingface-cli login` でログインしてからダウンロードしてください。

```bash
huggingface-cli login
huggingface-cli download google/gemma-4-E4B-it --local-dir "C:\path\to\Gemma4"
```

### 2. 起動 / Launch

```bash
git clone https://github.com/<your-account>/<this-repo>.git
cd <this-repo>
start.bat
```

初回起動時に以下が自動的に行われます / On first run, the launcher automatically:

- Python仮想環境 (`venv/`) を作成
- [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) を `backend/musubi-tuner/` にクローン
- お使いのGPUに合わせてPyTorchをインストール（GPU無しの場合はCPU版）
- キャプショナー用の別仮想環境 (`venv_captioner/`) を作成（Gemma-4使用時、`transformers`のバージョン要件がmusubi-tunerと異なるため分離しています）

起動後、ブラウザで `http://localhost:8001` が自動的に開きます。GUI上でダウンロードしたモデルのパスを指定して学習を開始してください。

The GUI opens automatically at `http://localhost:8001`. Point it at the model paths you downloaded in step 1 and start training.

### GPU / VRAM について

- `setup_check.py` がGPUのコンピュート・ケイパビリティを自動判定し、適切なPyTorchビルドをインストールします。特別な設定は不要です。
- GUI上のVRAM設定（low / balanced / 高VRAM）で `blocks_to_swap` とfp8精度が自動調整されるため、VRAMが少ない環境でも学習可能です。

The setup script auto-detects your GPU's compute capability and installs a matching PyTorch build — no manual configuration needed. Use the VRAM setting in the GUI (low / balanced / high) to trade off speed vs. VRAM usage on smaller GPUs.

## ライセンス / License

TBD

自作コード部分のライセンスは検討中です。同梱される [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) は起動時に別途クローンされ、そのライセンスに従います。モデル重みは各配布元のライセンスに従ってください。

License for the original code in this repo is not yet finalized. [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) is cloned separately at first run and is governed by its own license. Model weights are subject to their respective upstream licenses.
