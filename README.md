# インパルス応答型 打診検査ロボット (`acoustic-inspection-robot`)

Analog Discovery 3 (AD3) と接触型ピエゾ素子・マイクロサーボを用いた、非破壊打診検査ロボットの開発リポジトリです。  
機構／筐体設計（3DプリントCAD）と計測／信号処理ソフトウェアを疎結合に分離し、共同開発できる構成になっています。

## ディレクトリ構成

| パス | 役割 |
|---|---|
| `PROMPT.md` | 筐体設計用AIエージェントへの完全指示書（Phase 0 実寸ヒアリング〜CAD/検証/ビューア生成） |
| `AGENTS.md` | 本リポジトリを開くエージェント向けの作業規約 |
| `docs/SOP.md` | 実験操作手順書（SOP）・物理/信号処理/逆問題の理論背景・AD3配線前提 |
| `measurement/` | AD3（WaveForms SDK）ピエゾ波形収録・FFT解析・リアルタイムGUI・分類器学習スクリプト |
| `cad/` | パラメトリックCAD生成＋自動水密・干渉検証スクリプト |
| `stl/` | 3Dプリンタ出力用STLファイル群（印刷姿勢配置済み） |
| `step/` | CAD交換用STEPファイル群 |
| `preview/` | 組立プレビュー画像およびインタラクティブ3Dビューア（`viewer.html`） |

## 筐体設計の始め方（PC側クイックスタート）

1. リポジトリをクローンします：
   ```bash
   git clone https://github.com/yaiueno/acoustic-inspection-robot.git
   cd acoustic-inspection-robot
   ```
2. クローンした `acoustic-inspection-robot` フォルダをエージェント（AGY等）で開き、以下の1行を送ります：
   ```text
   PROMPT.md を読んで Phase 0 から開始して
   ```
3. 手元にある **サーボ・付属ホーン・ピエゾ素子・検査対象物（ビーカー等）** の実寸を定規／ノギスで測って回答すると、実寸ジャストの筐体CAD・STL・確認用3Dビューアが生成されます。
4. 生成後、`stl/`・`step/`・`cad/`・`preview/`・`README_ASSEMBLY.md` を `git add` / `commit` / `push` すれば、別PCやスマホ側からもすぐ確認・3Dプリントへ回せます。

## 計測スクリプトの使い方（AD3接続PC側）

```bat
cd measurement
pip install numpy scipy matplotlib scikit-learn joblib
run_gui.bat
```
（※ Digilent WaveForms / WaveForms SDK の事前インストールが必要です）
