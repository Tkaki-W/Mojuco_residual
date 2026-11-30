"""Gym 環境：1エピソード＝1回つかむ（1ステップ）。

観測（Actor）：十字の高さプロファイル 40点（短軸17・長軸23）、式の値（r, R, s, θ）、楕円の a, b → 46個
Critic だけ  ：本当の形（a, b, c, 中心の高さ）、キャリブレーションのずれ（x, y）、向きの誤差、摩擦 → 8個
観測の並び：[Actor の 46個 | Critic だけの 8個]（policy.py で Actor 側は後ろ8個を 0 にする）
行動：[-1,1]^4 → 指の長さ方向 ±3、はさむ方向 ±3、高さ ±2 [mm]、ロール ±10°
腫瘍はいつも原点・向き0（grasp.py の Tumor）。位置のずれ・向きの誤差は「推定した中心・向き」として、ハンドの置き方とプロファイルにだけ入れる
"""
import gymnasium as gym
import numpy as np

from .baseline import hand_pose, press_formula, radius_from_profile, sphere_formula
from .grasp import GraspSim, Tumor
from .observation import MAX_SLOPE, U, V, estimate, profile

N_ACTOR, N_PRIV = len(U) + len(V) + 6, 8   # プロファイル＋（r, R, s, θ, a, b）
# 補正の範囲（長さ方向・はさむ方向・高さ [mm]、ロール [度]）。ほかの run の方策を評価するときは、その run の値に戻す
#   run8 まで (3, 3, 2, 10)：細長い楕円体（a/b 2.0〜2.5）の失敗はすべて位置の3つが上限に張り付いていた
#   run9 (5, 5, 3, 10)：a/b 2.0〜2.5 の49個中、長さ方向が12個・はさむ方向が5個まだ上限（成功はしている）
#   run10 から (8, 6, 3, 10)。球の式は細長さを考えないので、そのずれは補正に任せる（楕円体専用の式にはしない）
ACT_SCALE = np.array([8.0, 6.0, 3.0, 10.0])
F_MIN = 0.5            # これより弱い押し方は「かすっただけ」[N]


def sample_tumor(rng, kind=None, shapes=None, fingers=2):
    """腫瘍をランダムに作る。fingers=2 なら2本でつまめる形（本体の楕円体で球の式の判定を満たす）、
    fingers=1 なら2本ではつまめず、1本で押せる形（press_formula の判定を満たす）だけ。
    shapes＝形と割合（例 {"sphere": 0.2, "ellipsoid": 0.8}）。kind を指定すると、その形だけ"""
    shapes = shapes or {"sphere": 0.5, "ellipsoid": 0.5}
    names, cum = list(shapes), np.cumsum(list(shapes.values()))
    while True:
        k = kind or names[int(np.searchsorted(cum / cum[-1], rng.random(), side="right"))]
        b = rng.uniform(7.5, 12.5)
        a, c = (b, b) if k == "sphere" else (b * rng.uniform(1.0, 2.5), b * rng.uniform(0.7, 1.0))
        e = rng.uniform(0.25, 0.75)
        rng.uniform(0, 180)   # もとは腫瘍の向き（いまは0に固定）。前の評価と同じ腫瘍になるように乱数だけ引く
        t = Tumor(a, b, c, c * (1 - 2 * e))
        r = radius_from_profile(t.visible_w, t.top, e > 0.5)
        two = sphere_formula(t.top, r).ok
        if fingers == 2 and two:
            return k, t
        if fingers == 1 and not two and press_formula(t.top, r).ok:
            return k, t


class GraspEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, kind=None, randomize=True, visual_mesh=False, shapes=None, fingers=2):
        """fingers=2：2本でつまむ（sphere_formula、run6 まで）。fingers=1：1本で押す（press_formula、run7）"""
        self.kind, self.randomize, self.shapes, self.fingers = kind, randomize, shapes, fingers
        self.sim = GraspSim(visual_mesh=visual_mesh)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (N_ACTOR + N_PRIV,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (4,), np.float32)

    def reset(self, seed=None, options=None):
        """options={"tumor": (形の名前, Tumor)} で腫瘍を指定できる（scripts/show_grasp.py 用）。ふだんはランダム"""
        super().reset(seed=seed)
        rng = self.np_random
        if options and "tumor" in options:
            self.shape_kind, self.tumor = options["tumor"]
        else:
            self.shape_kind, self.tumor = sample_tumor(rng, self.kind, self.shapes, self.fingers)
        t = self.tumor
        r_ = self.randomize
        calib = rng.uniform(-1, 1, 2) if r_ else np.zeros(2)          # 位置のずれ ±1
        yaw_err = rng.uniform(-3, 3) if r_ else 0.0                    # 楕円の向きの誤差 ±3°
        # 深度ノイズ・欠け・測れる傾きの上限（実機 D405：各点 σ 0.03〜0.3、約60°より急な面は測れない。observation.py）
        sigma, drop = (rng.uniform(0.05, 0.3), rng.uniform(0, 0.05)) if r_ else (0.0, 0.0)
        max_slope = rng.uniform(55, 65) if r_ else MAX_SLOPE
        mu = rng.uniform(0.5, 1.0) if r_ else 0.8                      # 摩擦
        # MuJoCo は接触する2つの摩擦の大きい方を使うので、ハンドだけでなく腫瘍・皮膚も同じ値にする
        self.sim.m.geom_friction[:, 0] = mu

        # 推定した中心・向き（腫瘍は原点・向き0なので、ずれそのもの）で測ったプロファイル → 球の式
        self.center = calib
        self.yaw = yaw_err
        pu, pv = profile(t, self.center, self.yaw, rng if r_ else None, sigma, drop, max_slope)
        R, r, a, b = estimate(pu, pv)                 # 測れなかった点（nan）は飛ばして計算
        # 測れなかった点は、方策には 0 で入れる（下の nan_to_num。実機でも同じ）
        self.sr = (sphere_formula if self.fingers == 2 else press_formula)(R, r)
        actor = np.concatenate([pu, pv, [r, R, self.sr.s, self.sr.theta, a, b]]) / 10.0
        priv = np.array([t.a, t.b, t.c, t.center_z, *(calib * 10), yaw_err, mu * 10]) / 10.0
        self.obs = np.nan_to_num(np.concatenate([actor, priv])).astype(np.float32)
        return self.obs, {}

    def step(self, action):
        act = np.clip(action, -1, 1) * ACT_SCALE
        pose = hand_pose(self.sr, act=tuple(act), center=self.center, yaw=self.yaw)
        self.result = res = self.sim.grasp(self.tumor, pose)
        c = res.contact
        miss = not c.gel_force > 0          # ゲルが腫瘍から力を受けていない＝空振り
        weak = c.gel_force < F_MIN
        success = bool(not miss and not weak and c.cop_dist < 1.0 and not c.forbidden)
        if miss:
            reward = -2.0
        else:
            reward = -min(c.cop_dist, 5.0) / 2 - 1.0 * bool(c.forbidden) - 0.5 * weak + 1.0 * success
        info = {"success": success, "cop_dist": float(c.cop_dist) if not miss else 10.0,
                "forbidden": bool(c.forbidden), "miss": miss, "kind": self.shape_kind}
        return self.obs, float(reward), True, False, info
