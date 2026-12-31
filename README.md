# 停電した部屋で、手探りだけでコンセントにプラグを挿すロボット

真っ暗な部屋で、ロボットアームがプラグの先で壁をなぞり、手ごたえだけを頼りに非常用電源のコンセントを探して挿します。
カメラは使いません。穴の位置は上下左右に最大 ±12 mm ずれていて、穴と刃のすき間は片側 0.4〜0.5 mm です。

![学習した AI の実行画面。壁をなぞって穴を探し、プラグを挿すとランプが点く](docs/demo.gif)

学習した AI の実行画面です (等速)。左上: プログラムの表示。左下: 手元の拡大 (人が見るためのもので、AI には渡していません)。右: 部屋全体。

## 動かしてみる

学習済みの AI を、画面の中で 10 回続けて動かします。GPU は要りません。提出した動画は、この画面を録画したものです。

```bash
git clone https://github.com/yoshi660/blackout-plug.git
cd blackout-plug
pip install -r requirements.txt
python scripts/play.py
```

穴の位置・壁までの距離・傾き・摩擦は、毎回ランダムに選び直します。
AI が動かすのは、壁の手前から探して挿すまでです。近づく動きと、抜いて離れる動きは、あらかじめ決めてあります。

## 結果

<!-- RESULT -->

穴のずれ ±12 mm、各 2,048 回の比較です。

| 方式 | 10 秒以内に挿せた割合 | 30 秒以内 | 時間 (中央値) | 接触力の最大値 (中央値) |
|---|---|---|---|---|
| **強化学習 (提案)** | 98.6% | 99.7% | 3.0 秒 | 23 N |
| なぞる + 推定AI | 59.6% | 70.1% | 5.4 秒 | 66 N |
| 傾けてなぞる (AIなし) | 50.8% | 66.4% | 7.4 秒 | 66 N |
| らせん探索 (AIなし) | 25.6% | 66.4% | 12.9 秒 | 46 N |

<!-- /RESULT -->

- 物理シミュレーション (MuJoCo) 上の結果です。実機では確かめていません。
- 「なぞる + 推定AI」は、動きは人が決めて、穴の位置の推定だけを AI に任せた方式です。
- 接触力は、成功と判定するまで (17 mm の刃が 15.5 mm 入るまで) の値です。

![時間とともに増える成功の割合](docs/figures/success.png)

## 工夫した点

1. **プラグを傾け、刃の「角」でなぞる。** まっすぐ滑らせると、高さが 1 mm 違うだけで穴を素通りします。傾けると、引っかかる高さの幅が 1 mm から 7 mm に広がります。掛かったら傾きを戻して押し込む動きは、AI が自分で見つけました (戻すことを禁じると、64 回中 1 回も挿せません)。
2. **穴の場所を「地図」として思い描く。** 触った記憶から、穴がありそうな場所の確率を出します。AI が何を考えて動いているかが、目で見て分かります。
3. **難しさを自動で上げる。** 穴のずれを ±3 mm から始め、成功率に合わせて ±12 mm まで広げます。始めから ±12 mm で学習させると、AI は壁に触ること自体をやめてしまい、1 回も挿せるようになりませんでした。

<!-- ABLATION -->

工夫を 1 つずつ外して、同じ量を学習し直した結果です (10 秒以内に挿せた割合、各 4,096 回)。

| 学習のさせ方 | 穴のずれ ±4 mm | ±8 mm | ±12 mm |
|---|---|---|---|
| すべての工夫あり (提案) | 97.8% | 98.7% | 98.7% |
| 難しさの自動調整を外す | 0.0% | 0.0% | 0.0% |
| 傾ける動きを外す | 87.8% | 85.8% | 56.1% |
| 推定マップを外す | 93.6% | 90.8% | 89.0% |

<!-- /ABLATION -->

探り方の例です。片方の刃だけが穴に掛かると、地図の候補が 2 か所に分かれ、もう一方へ移って挿し直します。

![探り方の 4 段階](docs/figures/story.png)

## 仕組み

1. **感じる** 手首の力センサ (6 成分) と手先の位置を、1 秒に 20 回読む
2. **覚える** 触った感触を GRU (記憶をもつニューラルネット) にためる
3. **思い描く** 穴がありそうな場所を、25 × 25 マスの確率の地図で表す
4. **動く** 地図と記憶から、なぞる向きと速さ・押す力・ひねり・傾きを決める

決めた動きは、力とインピーダンスの制御 (500 Hz) が関節トルクに直して実行します。
学習は、強化学習 (PPO) と「穴の位置当て」の教師あり学習を同時に行います。GPU 上の 4,096 台で約 30 分です。

## 学習する (Google Colab)

[notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) を Colab で開き、ランタイムのタイプを GPU (T4 で可) にして、上から順に実行します。
コードはノートに埋め込んであるので、ほかの準備は不要です。

コマンドで実行する場合 (NVIDIA GPU のある Linux):

```bash
pip install -r requirements.txt mujoco-warp==4.2.0
python scripts/check_warp.py                                                   # GPU の物理が CPU と一致するかを確認
python train.py --sim warp --envs 4096 --iters 600 --eval 4096 --out runs/main  # 本番の学習 (T4 で約 30 分)
python train_belief.py --sim warp --envs 4096 --iters 150 --out runs/belief     # 比較用: 推定だけを学習
python scripts/compare.py --envs 2048 --out runs/compare                        # 4 方式の比較と、条件を変えた評価

# 工夫を 1 つずつ外した比較
python train.py --sim warp --envs 4096 --iters 600 --eval 4096 --offset-start 0.012 --out runs/no_curr  # 難しさの自動調整なし (始めから ±12 mm)
python train.py --sim warp --envs 4096 --iters 600 --eval 4096 --no-tilt --out runs/no_tilt             # 傾ける動きなし
python train.py --sim warp --envs 4096 --iters 600 --eval 4096 --no-belief --out runs/no_belief         # 推定マップなし
```

## 評価 (普通の PC の CPU で動く)

学習済みモデルは `runs/main/last.pt` にあります。

```bash
pip install -r requirements.txt
python scripts/evaluate.py --method policy --ckpt runs/main/last.pt --offset 12 --episodes 256   # 学習済みモデルの評価
python scripts/evaluate.py --method spiral --offset 12 --episodes 96 --limit 30                  # AI なしのらせん探索
python scripts/tilt_test.py                                                                      # 予備実験: 傾きと引っかかりやすさ
python scripts/tilt_use.py                                                                       # 学習した AI の傾きの使い方と、傾きを戻せなくしたときの成績
```

## 動画・図・レポートを作る

```bash
python scripts/record_play.py --out runs/video/play.mp4   # play.py の実行画面を録画する (Windows 11 用)
python scripts/make_gif.py                                # この README の動く画像
python scripts/make_story.py record                       # 学習した AI を 160 回動かして記録する (1〜2 分)
python scripts/make_story.py                              # 記録から、写真つきの図と統計を作る
python scripts/make_figures.py                            # グラフ
python scripts/make_report.py --account アカウント名        # レポート (PDF)
```

## フォルダ

| 場所 | 中身 |
|---|---|
| `blackout_plug/scene.py` | ロボット・プラグ・コンセントのモデル |
| `blackout_plug/control.py` | 力とインピーダンスの制御 |
| `blackout_plug/env.py` | 課題 (観測・行動・報酬) |
| `blackout_plug/nets.py` | 記憶・推定マップ・行動のニューラルネット |
| `blackout_plug/ppo.py` | 学習と評価 |
| `blackout_plug/baseline.py` | 比較相手 (らせん探索、傾けてなぞる) |
| `blackout_plug/sim.py` | CPU (MuJoCo) と GPU (MuJoCo Warp) を切り替える層 |
| `blackout_plug/film.py`, `hud.py` | 部屋のセットと、試行の記録・図の部品 |
| `scripts/play.py` | 学習した AI を画面の中で動かす |
| `runs/main`, `runs/compare` | 学習済みモデルと、方式の比較の結果 |
| `runs/no_curr`, `runs/no_tilt`, `runs/no_belief` | 工夫を外した比較の結果 (学習ログの最後の部分) |

## 出典

- `assets/panda`: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) の Franka Emika Panda (Apache License 2.0)
- 物理シミュレータ: [MuJoCo](https://github.com/google-deepmind/mujoco)、[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)
