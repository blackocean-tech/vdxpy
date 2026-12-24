# vdxpy

**[VDXP](https://github.com/blackocean-tech/vdxp)（Visual Data eXchange Protocol）の Python 実装 — ファイルを HDMI の映像信号として一方向に送る**

[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

vdxpy はファイルを画面上の視覚的セルパターンとして符号化し、HDMI + USB キャプチャデバイスでキャプチャして受信側でデコードします。ネットワーク接続も USB ドライブも使いません。転送のたびに SHA-256 を比べて結果を確認してください。

![VDXP 概要](vdxp.png)

```
[送信PC] → 画面にセルパターン表示 → HDMI 出力 →
  → [USB キャプチャデバイス] → USB →
  [受信PC] → デコード → ファイル復元 → SHA-256 を比較
```

---

## クイックスタート（~100 KB/s）

### 要件

- Python 3.10+
- USB HDMI キャプチャデバイス（動作確認済み: [USB-CVHDUVC2](https://www.sanwa.co.jp/product/syohin?code=USB-CVHDUVC2)、~¥15,000）
- PC 2台（または 1台で HDMI ループバック）

### インストール

```bash
pip install -r requirements.txt
```

### ファイル送信

送信 PC の HDMI 出力をキャプチャデバイスにつなぎ、画面の表示を「拡張」にします。

```bash
# 送信PC（ESC を押すまでパターンを繰り返し表示）
python src/sender.py secret.pdf --profile cvhduvc2 --screen 1 --loop

# 受信PC（USB デバイスでキャプチャ）
python src/receiver.py --profile cvhduvc2 --device 0 --output received.pdf
```

`--screen` は表示先の画面番号（0 = メイン）、`--device` はキャプチャデバイスの番号です。環境に合わせて変えてください。

### 検証

受信プログラムはファイル全体を照合しないため、ハッシュを自分で比べてください。一致しない場合や、受信側がフレームの不足を報告した場合は、そのファイルを使わないでください。

```bash
# Linux / Git Bash（それぞれの PC で実行）
sha256sum secret.pdf      # 送信側
sha256sum received.pdf    # 受信側
```

```powershell
# Windows PowerShell（それぞれの PC で実行）
Get-FileHash -Algorithm SHA256 secret.pdf      # 送信側
Get-FileHash -Algorithm SHA256 received.pdf    # 受信側
```

---

## 仕組み

vdxpy はデータを画面上の視覚的セルパターンとして符号化します:

1. **送信側** がファイルをチャンクに分割し、Reed-Solomon 誤り訂正を適用、各チャンクを色/グレースケールセルのグリッドとして HDMI 出力に描画
2. **キャプチャデバイス** が HDMI 信号を USB 経由でデジタル化
3. **受信側** がセル値をデコード、RS で誤り訂正、ファイルを再構成

### 主要技術

- **BGR 立方体頂点 8色パレット** — クロマ距離を最大化し MJPEG 圧縮アーティファクトに耐える
- **Y-only グレースケール (Y16/Y32/Y64)** — クロマサブサンプリング干渉を完全に排除
- **フィンガープリントスキップ** — 32セルハッシュで重複フレームを ~0.1ms で識別
- **3段階デコードフィルタ** — フィンガープリント → ヘッダのみ → フルデコード、CPU 負荷を最小化
- **プロファイルシステム** — デバイスと環境ごとに最適化されたプロファイル

---

## 制限事項

- **一方向なのは映像データの流れだけです。** VDXP 自体は、受信側から送信側へ何も送りません。ただし HDMI には DDC や CEC など逆方向の通信が可能な制御信号があり、USB も双方向です。VDXP はこれらを遮断しないため、ハードウェアで強制された一方向の隔離にはなりません。
- **認証済みのセキュリティ製品ではありません。** 認証を受けたデータダイオードではなく、そのまま置き換えられるものでもありません。分離されたネットワークやシステムの間で使う場合は、組織のセキュリティ規程に従ってください。
- **ファイル全体の自動照合はありません。** 受信プログラムはハッシュを比較しません。転送のたびに SHA-256 を比べてください。

---

## 性能

| 構成 | スループット | ハードウェア |
|------|------------|------------|
| Free (MJPEG, 8色, cs8) | ~100 KB/s | CVHDUVC2 または互換 USB2.0 MJPEG キャプチャ |
| Accelerated Engine 使用時 (YUY2, Y32, cs1) | ~15,000 KB/s | USB3.0 YUY2 デバイス + Accel Engine |

参考値であり、保証値ではありません。どちらも PC 1 台で送信と受信を兼ねて測定しました。無償版は 1.45 MB、Accelerated Engine は 50 MB のファイルを使っています。

---

## 独自プロファイルの構築

異なるハードウェアをお持ちの場合、診断ツールで最適化できます。リポジトリの直下で実行してください:

```bash
# Windows PowerShell の場合: $env:PYTHONPATH = "src"
export PYTHONPATH=src

# デバイスの色マージンと ECC 使用率を測定
python tools/diagnose.py --profile cvhduvc2 --device 0 --num-frames 30

# 1フレームをキャプチャして視覚的に確認
python tools/snap_frame.py --profile cvhduvc2 --device 0

# キャプチャデバイスの実際の色分布を調査
python tools/probe_colors.py --profile cvhduvc2 --device 0
```

詳細はチューニングガイド（Accelerated Engine に付属）を参照してください。

---

## 代替手段との比較

| ソリューション | スループット | コスト | タイプ |
|--------------|------------|------|--------|
| **vdxpy + Accel** | **15.1 MB/s** | お問い合わせ | ソフトウェア + USB キャプチャ |
| **vdxpy (Free)** | **100 KB/s** | **無料 + デバイス代** | OSS + USB キャプチャ |
| libcimbar | 106 KB/s | 無料 | カメラベース OSS |
| TGXf | ~4 KB/s | 無料 | QR コードストリーム |
| 光ファイバデータダイオード | 1--100 Gbps | $5,000--$100,000+ | 専用ハードウェア |

vdxpy の値は上記の参考値です。データダイオードは一方向の転送をハードウェアで強制しますが、vdxpy は強制しないため、同等ではありません。[制限事項](#制限事項)を参照してください。

---

## ユースケース

- **工場・検査設備** — ネットワークにつないでいない PC から、ログや計測データを取り出す
- **実験設備** — USB ドライブを使わずに計測結果を写す
- **評価** — 汎用の機材で一方向のファイル転送を試す

取り扱う権限のあるデータとシステムにだけ使ってください。

---

## Accelerated Engine

オプションの Accelerated Engine により、USB3.0 YUY2 ハードウェアとの組み合わせで、当方の測定では無償版の約 150 倍のスループットになりました:

- カスタム Cython Reed-Solomon デコーダ（Berlekamp-Massey + Chien + Forney）
- OpenMP 並列ブロックデコード（当方の復号ベンチマークで creedsolo 比最大 90.5 倍）
- ゼロコピーメモリアクセスによる最適化セルサンプリング

Accelerated Engine は動作確認済み USB キャプチャデバイスとのセットで国内向けに有償提供可能です。
詳細はお問い合わせください: **contact@blackocean.tech**

---

## フィードバック

バグ報告や機能リクエストは [Issues](https://github.com/blackocean-tech/vdxpy/issues) で受け付けています。現時点ではプルリクエストのレビューは行っていません。

---

## ライセンス

MIT License. 詳細は [LICENSE](LICENSE) を参照。

