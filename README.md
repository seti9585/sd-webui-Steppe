# sd-webui-Steppe

reForge txt2img extension for SDXL and Illustrious. Open Steppe and enable it. Choose a base size divisible by 16, up to 1,048,576 pixels. For example, 896 x 1152 becomes 1792 x 2304.

- Latent Blend uses Hires.fix at exactly 2x with a Latent upscaler. The initial 0.35 mixes 35% Steppe with 65% of the selected interpolation. You can change the Hires checkpoint.
- Detail Injection adds the high-frequency part of the latent difference. This is experimental and may amplify artifacts.
- Standalone runs with Hires.fix off and skips the second sampling pass. Strength only affects Hires modes.

Keep PiD off. Steppe operates on FLUX.2 latents. The extension decodes SDXL to RGB, then uses the FLUX.2 VAE to encode and decode. Hires modes re-encode with the second checkpoint's active VAE. Large outputs use overlapping tiles. PNG Info keeps the base Size.

## 日本語

reForge の txt2img で Steppe を有効にします。SDXL・Illustrious が対象です。ベースの縦横は16の倍数、合計1,048,576画素までです。896×1152 は 1792×2304 に拡大します。

- Latent Blend は Hires.fix の Latent 系を2倍に設定して使用します。初期値では選択中の補間結果を65%、Steppe を35%混ぜます。Hires 用チェックポイントを変更できます。
- Detail Injection は両者の差から細かい成分を抽出して加えます。ノイズも強まる可能性があります。
- Standalone は Hires.fix を切って使用します。2回目のサンプリングは行いません。強度設定は Hires 用です。

PiD はオフにしてください。SDXL をいったん RGB に戻し、FLUX.2 VAE を介して Steppe で拡大します。Hires 時は切り替え後の VAE で再エンコードします。大きな画像はタイル分割してデコードします。PNG Info の Size にはベース寸法を残します。


## Installation / 導入

Target / 対象: reForge `579a9c97`.

1. Copy `sd-webui-Steppe` into `extensions`. If upgrading from the development build, keep the old folder outside the WebUI extension search path. Loading both scripts will register Steppe twice.
2. Place the two files below under the WebUI model directory. Rename the FLUX.2 VAE to `flux2_ae.safetensors`. Do not select it as the SDXL VAE.
3. Restart the WebUI. Use the host Python environment with CUDA, BF16 support, PyTorch, einops and safetensors. No separate ComfyUI installation or downloads at runtime are required.

1. `sd-webui-Steppe` を `extensions` に配置します。開発版への上書きは避け、旧版と新版のスクリプトを同時に読み込まないようにしてください。
2. WebUIのモデルフォルダに以下の2ファイルを置きます。FLUX.2の `ae.safetensors` は改名し、SDXL用のVAEとして選択しないでください。
3. WebUIを再起動し、txt2imgで有効にします。CUDAとBF16に対応したGPU、WebUI側のPyTorch・einops・safetensorsを使います。ComfyUIの導入や起動時のダウンロードは不要です。

| Source / 入手先 | Path under models / 配置先 | SHA-256 |
|---|---|---|
| [TensorForger Steppe](https://huggingface.co/TensorForger/Steppe-Flux.2) | `Steppe/steppe_flux_2_200M_1step.safetensors` | `66adb14dab1db5115f3db3d9ee439ca528d630c92734ecc6542c8284b48a092a` |
| [FLUX.2 VAE](https://huggingface.co/black-forest-labs/FLUX.2-dev) | `VAE/Steppe-PiD/flux2_ae.safetensors` | `868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3` |

Start with **Latent Blend**, **0.35**, **Auto**, guidance **1**. Use a base size of at least 64 pixels per side. The worker checks both hashes before loading. If skipped, check the terminal and look for Steppe fields in PNG Info.

初回は **Latent Blend、0.35、Auto、guidance 1** を推奨します。各辺は64px以上です。処理前に両ファイルのハッシュを照合します。適用されない場合はコンソールとPNG InfoのSteppe欄を確認してください。

## Credits / 出典

- [TensorForger ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe/tree/42e290d3c7d11fe8fec4f3a74e5493027f5e7542) — `steppe_flux/flux_transformer.py` retains the network. `steppe_flux/__init__.py` adapts loading, packing and sampling for one FLUX.2 image at a time. See [MIT license](steppe_flux/LICENSE) and [upstream notice](steppe_flux/NOTICE). The notice describes the full upstream project.
- [NVIDIA PiD](https://github.com/nv-tlabs/PiD) and [Black Forest Labs FLUX.2](https://github.com/black-forest-labs/flux2) — `flux_vae.py` retains the raw autoencoder with BF16-safe interpolation. See [NVIDIA notice](LICENSE-NVIDIA) and [Apache 2.0](LICENSE-Apache-2.0).
- Weights are supplied separately under their respective terms. 重みは同梱していません。各配布元の利用条件をご確認ください。
