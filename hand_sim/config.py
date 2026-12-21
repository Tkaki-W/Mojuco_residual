"""寸法と設定（単位：mm・度。MuJoCo に渡すときに m・rad に直す）

座標は CAD と同じ（ハンドの座標系）：
  x＝横（指先側から見て右が＋、ゲル指が＋側）、y＝指の長さ方向（指先が −y）、z＝上下（手の甲が＋、ゲルは −z を向く）
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


@dataclass
class HandConfig:
    # --- 関節の位置（CAD） ---
    roll_axis_x: float = 20.0      # ゲル指 +20、パッド指 -20（スライド0のとき）
    roll_axis_z: float = -19.0
    mount_y: float = -73.2         # 取り付け面（屈曲1から38.5根元側）
    flex1_y: float = -111.7
    flex2_y: float = -158.7        # 屈曲1から47

    # --- ゲル（ゲル指） ---
    window_face_z: float = -29.2   # ゲル窓の面（ロール軸の10.2下）
    gel_x: tuple = (13.3, 29.3)    # ゲル窓の面の範囲（断面方向16）
    gel_y: tuple = (-226.7, -208.7)  # 同（長さ方向18）
    marker_center: tuple = (21.3, -217.7)  # ガラス窓10×10の中心＝タイルの中心＝ゲル中心
    gel_t: float = 7.0             # ゲルの厚み（窓の面からの出っ張り）。固定。run10 までは 2.0、run11 から 7.0
    tile: float = 1.5              # タイル1枚の大きさ（マーカーの間隔）

    # --- パッド（パッド指） ---
    pad_face_z: float = -34.26     # パッド面（ロール軸の15.26下）
    pad_center: tuple = (-18.7, -217.7)

    # --- 指先の断面の外形（CAD の x, z。assets/hulls の指先部分 y −240〜−195 を断面に投影した凸包）---
    # 式の中で、指どうしのすき間・皮膚や腫瘍とのすき間を見るのに使う（ゲルは gel_x と gel_t の箱で別に見る）
    gel_outline: tuple = ((5.8, -18.7), (13.3, -29.2), (29.3, -29.2), (31.8, -25.7),
                          (36.8, -18.7), (36.8, -5.2), (5.8, -5.2))          # センサの枠＋指の本体
    pad_outline: tuple = ((-29.2, -25.3), (-25.5, -33.1), (-23.7, -34.3), (-13.7, -34.3),
                          (-11.9, -33.1), (-8.2, -25.3), (-8.2, -16.0), (-29.2, -16.0))
    frame_tip: float = 15.5        # ゲル中心から、センサの枠の指先側の端までの長さ方向の距離

    # --- 動き ---
    # スライドの範囲（CAD の位置からの量）。実機は内側の限界でロール軸の間隔が50mm（CAD は40mm）なので、
    # 片側5mm外が下限。動ける幅はゲル指15.0・パッド指16.0mm（rl/calib_joint.py、2026/11/23）なので、狭いほうに合わせて 5＋15
    slide_min: float = 5.0
    slide_max: float = 20.0
    flex1_torque: float = 0.15     # 屈曲1のトルク上限 [N·m]【仮】
    flex1_target: float = 60.0     # 屈曲1の目標角（ここまで閉じようとする。止まるまで閉じるための大きめの値）
    flex1_speed: float = 60.0      # 何もないときの閉じる速さ [deg/s] の目安（関節の粘性で決める）
    close_time: float = 1.5        # 閉じる時間の上限 [s]
    settle_vel: float = 0.5        # これより遅く [deg/s] なったら「止まった」

    # --- 接触（めり込み 0.5〜1mm を目標に調整） ---
    contact_solref: tuple = (-300.0, -8.0)    # 負＝(剛性 N/m, 減衰)。φ20・25%で約0.7mm めり込む
    contact_solimp: tuple = (0.95, 0.99, 0.001, 0.5, 2.0)
    # 皮膚だけ柔らかくする（皮膚ゲルはアスカーC7。ゲル・パッドを少し押し込めるように）。皮膚との接触はこの値を使う（solmix を大きく）
    # 値は仮（実機の皮膚ゲルを押して合わせる）。−60 でゲルの縁を約1.3mm 押し込むと約0.4N
    skin_solref: tuple = (-60.0, -4.0)
    skin_solimp: tuple = (0.95, 0.99, 0.001, 0.5, 2.0)
    friction: float = 0.8

    # --- シミュレーション ---
    timestep: float = 0.0005       # 1ms だと接触が不安定になる

    @property
    def r_g(self):
        """ゲル指：ロール軸→ゲル表面"""
        return self.roll_axis_z - (self.window_face_z - self.gel_t)

    @property
    def A(self):
        """屈曲1→ゲル中心（長さ方向）"""
        return self.flex1_y - self.marker_center[1]


@dataclass
class BaselineConfig:
    Z: float = 29.0          # ロール軸の高さ（皮膚から、ゲル直上の断面で）。scripts/z_sweep.py で選んだ
    # ロール角はゲル指・パッド指で別々に、腫瘍ごとに式の中で選ぶ（baseline.sphere_formula）。
    # 候補の範囲と、選ぶときの基準の角度（浅い腫瘍はこの角度のまま。今までの45°）
    roll_ref: float = 45.0
    roll_gel_range: tuple = (20.0, 60.0)
    roll_pad_range: tuple = (20.0, 70.0)
    roll_step: float = 1.0
    # パッド指はゲル指と干渉しないように、式の位置より pad_extra_slide [mm] 外に開いてから閉じる（ロール45°固定のときの値は4）。
    # ロールを左右別に選ぶようになってからは、指どうしのすき間を式の中で見るので 0
    pad_extra_slide: float = 0.0
    min_gel_low: float = 0.2     # ゲルの一番下の高さ（皮膚とのすき間の予測）。これ以上なら皮膚に当てない構え
    max_indent: float = 0.5      # ゲルをこれより深く皮膚に押し込まない [mm]。深いと皮膚からの力が20%を超える（φ20・75% で1.2mm押すと61%）
    max_indent_pad: float = 5.0  # パッド指は皮膚に触れてよいので、深めまで許す [mm]
    min_finger_gap: float = 3.0  # ゲル指とパッド指の断面のすき間の下限 [mm]。断面だけで見ているので、2 だと φ15 で指先どうしが当たる
    min_frame_clear: float = 0.5 # センサの枠・指の本体と皮膚・腫瘍のすき間の下限 [mm]
    max_theta_gel: float = 40.0  # ゲル指の屈曲1の止まる角度の上限 [度]
    max_theta_pad: float = 60.0


@dataclass
class TrainConfig:
    """学習の設定（scripts/train.py・eval.py・plot_progress.py が使う）。PC に合わせてここを書きかえる"""
    name: str = "run12"            # 結果の保存先 results/<name>（run8＝観測を実機 D405 に合わせた版、run9・run10＝補正の範囲を広げた版、run11＝ゲルの厚み7mm、run12＝2本だけ・ロール左右別）
    total_steps: int = 150_000    # つかむ回数の合計（途中から続けるときも「合計」で数える）
    # 学習で出す形と割合（合計は1でなくてよい）。sphere＝球、ellipsoid＝楕円体。球は球の式でほぼ成功するので少なめにする
    shapes: dict = field(default_factory=lambda: {"sphere": 0.2, "ellipsoid": 0.8})
    n_envs: int = 22               # 並列の数。1本あたりメモリ約0.3GB。コア数（24）より少し少なめ。増やしても速くならない
    video_every: int = 25_000      # 学習中に動画を保存する間隔。0 なら作らない（メモリ節約）
    checkpoint_every: int = 50_000 # 途中の方策を保存する間隔
    # PPO（1回つかむ＝1ステップのエピソードなので gamma＝0）
    n_steps: int = 128             # 1回の更新までに1並列あたりつかむ回数
    batch_size: int = 256
    n_epochs: int = 10
    learning_rate: float = 3e-4
    net_arch: tuple = (128, 128)
    log_std_init: float = -1.0     # 最初の探索のばらつき（−1 で ±1mm 程度。球の式の近くから始める）
    seed: int = 0
    n_eval: int = 150              # 評価：形ごとに使う腫瘍の数（seed 10000〜 で固定。どの run も同じ腫瘍で比べる）


# 当たったら失敗になる組み合わせ（部品の名前の頭 → 相手）
FORBIDDEN = {
    # ゲル×皮膚は、皮膚からの力の割合で別に判定する（contact.py）
    "gel_tile": {"pad"},
    "gel_rim": {"pad"},
    "sensor_frame": {"tumor", "skin", "pad"},
    "gelfinger_body": {"tumor", "skin", "pad"},   # 左右の指どうしがぶつかるのも失敗
    # パッド指は皮膚に触れてよい（当たり方も問わない）。ゲル指との干渉だけ失敗（上の "pad"）
    "palm": {"tumor", "skin"},
}
GEL_SKIN_RATIO = 0.2   # ゲルが皮膚から受ける力が、ゲルにかかる力全体のこの割合以下なら許す

DEFAULT_HAND = HandConfig()
DEFAULT_BASELINE = BaselineConfig()
TRAIN = TrainConfig()
