# インパルス応答型 打診検査ロボット (`acoustic-inspection-robot`)

Analog Discovery 3 (AD3) と接触型ピエゾ素子・マイクロサーボを用いた、非破壊打診検査ロボットの開発リポジトリです。  
機構／筐体設計（3DプリントCAD）と計測／信号処理ソフトウェアを疎結合に分離し、共同開発できる構成になっています。

## 最終採用筐体（Dual-Piezo 2-Way + 14×14 M3 グリッド板）

![Dual-Piezo 2-Way Chassis](preview/dual_piezo_hero.png)

- **駆動・計測構成**: シングル **MG90S** サーボ ＋ **Ø27 mm 圧電セラミック素子 × 2**（Ch1: 防振底面ステージでの構造応答計測 ／ Ch2: 幅 20 mm アーム先端での打撃力 $F(t)$ 計測）
- **光学定盤風 M3 グリッドベース**: `142.0 × 142.0 × 7.5 mm`・`14 × 14`（10 mm ピッチ / 196穴＋裏面 M3 ナットポケット）。固定ネジ 4 本でスタンド／ステージを 10 mm 単位で移設でき、大小の容器・対象物に対応
- **造形・検証基準**: 全 6 パーツすべて `≤ 145 × 145 mm`（2020 年以前の小型ベッド機対応）・完全サポートレス・M3 ネジ＋M3 六角ナット締結（インサート不要）・全 STL 水密（`is_watertight == True`）＆静的／動的干渉 `0.00 mm³` 検証済（総重量約 `249.8 g` PLA 換算）

**クイックリンク（印刷・組立時はまずこちらを参照）**:
- 組立・BOM・スライサー設定ガイド: [`README_ASSEMBLY.md`](README_ASSEMBLY.md)
- 印刷用 STL（6 パーツ）: [`stl/dual_piezo/`](stl/dual_piezo/)
- 編集用 STEP（6 パーツ＋全体組立）: [`step/dual_piezo/`](step/dual_piezo/)
- パラメトリック CAD 生成スクリプト: [`cad/build_dual_piezo.py`](cad/build_dual_piezo.py)
- 動作デモ動画（EEVEE 4.0 秒）: [`preview/dual_piezo_demo.mp4`](preview/dual_piezo_demo.mp4)
- 自動検証レポート（寸法・体積・干渉値）: [`preview/dual_piezo_report.json`](preview/dual_piezo_report.json)

## 設計バリエーション一覧

| バリエーション | 位置づけ・特徴 | STL / STEP | CAD スクリプト | プレビュー |
|---|---|---|---|---|
| **`dual_piezo`** | **最終採用・推奨**（Single MG90S＋2-Way デュアルピエゾ＋14×14 M3 グリッド） | [`stl/dual_piezo/`](stl/dual_piezo/)（6パーツ） / [`step/dual_piezo/`](step/dual_piezo/) | [`cad/build_dual_piezo.py`](cad/build_dual_piezo.py) | [`dual_piezo_hero.png`](preview/dual_piezo_hero.png) / [`dual_piezo_demo.mp4`](preview/dual_piezo_demo.mp4) |
| **`option_a`** | 試作案（ラック＆ピニオン自動接近・MG90S × 2 サーボ） | [`stl/option_a/`](stl/option_a/)（8パーツ） / [`step/option_a/`](step/option_a/) | [`cad/build_option_a.py`](cad/build_option_a.py) | [`option_a_hero.png`](preview/option_a_hero.png) / [`option_a_demo.mp4`](preview/option_a_demo.mp4) |
| **`v1`** | 初期試作（シングルピエゾ水平スイング・7パーツ） | [`stl/`](stl/)（`01..07_*.stl`） / [`step/`](step/)（`00..07_*.step`） | [`cad/build_chassis.py`](cad/build_chassis.py) | [`viewer.html`](preview/viewer.html) / [`blender_hero.png`](preview/blender_hero.png) / [`demo_video.mp4`](preview/demo_video.mp4) |

## ディレクトリ構成

| パス | 役割 |
|---|---|
| `PROMPT.md` | 筐体設計用AIエージェントへの完全指示書（Phase 0 実寸ヒアリング〜CAD/検証/ビューア生成） |
| `AGENTS.md` | 本リポジトリを開くエージェント向けの作業規約 |
| `README_ASSEMBLY.md` | 最終採用筐体（Dual-Piezo 2-Way）の部品表・推奨スライサー設定・組立／配線手順 |
| `docs/SOP.md` | 実験操作手順書（SOP）・物理/信号処理/逆問題の理論背景・AD3配線前提 |
| `measurement/` | AD3（WaveForms SDK）ピエゾ波形収録・FFT解析・リアルタイムGUI・分類器学習スクリプト |
| `cad/` | パラメトリックCAD生成＋自動水密・干渉検証・Blender動画レンダリングスクリプト |
| `stl/` | 3Dプリンタ出力用STLファイル群（印刷姿勢配置済み：`dual_piezo/`, `option_a/`, 初期 `v1`） |
| `step/` | CAD交換用STEPファイル群（`dual_piezo/`, `option_a/`, 初期 `v1`） |
| `preview/` | レンダリングPNG・動作MP4・Blenderシーン（`.blend`）・検証JSON・3Dビューア（`viewer.html`） |

## CADの再生成・カスタマイズ方法

1. リポジトリをクローンします：
   ```bash
   git clone https://github.com/yaiueno/acoustic-inspection-robot.git
   cd acoustic-inspection-robot
   ```
2. サーボ実寸や対象物サイズを変更して再生成する場合は、[`cad/build_dual_piezo.py`](cad/build_dual_piezo.py) 冒頭の `PARAMS` を編集して実行します（`build123d` / `manifold3d` / `trimesh` 環境が必要。各バリエーションの仕様書・品質ゲートは [`PROMPT.md`](PROMPT.md) を参照）：
   ```bash
   python cad/build_dual_piezo.py
   ```
3. 変更後は水密チェック・静的／動的干渉チェックが通った `stl/`・`step/`・`preview/`・`README_ASSEMBLY.md` をコミット＆プッシュしてください。

## 計測スクリプトの使い方（AD3接続PC側）

```bat
cd measurement
pip install numpy scipy matplotlib scikit-learn joblib
run_gui.bat
```
（※ Digilent WaveForms / WaveForms SDK の事前インストールが必要です）
