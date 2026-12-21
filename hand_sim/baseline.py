"""球の式（ベースライン）と、ハンドの置き方。単位 mm・度。

腫瘍を半径 r の球とみなして、2本でつまむ構えを決める（楕円体との違いは強化学習の補正に任せる）
  sphere_formula：ロール角をゲル指・パッド指で別々に選ぶ（高さ Z＝29 固定）。深い腫瘍は皮膚に少し押し込む
Stance（構え）を返し、hand_pose で補正を足してハンドを置く。
"""
import math
from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_BASELINE, DEFAULT_HAND, BaselineConfig, HandConfig


def radius_from_profile(w, R, embed_over_half: bool):
    """見えている幅 w と てっぺんの高さ R から半径 r（埋没50%超は弦から求める）"""
    if embed_over_half:
        return (w * w / 4 + R * R) / (2 * R)
    return w / 2


@dataclass
class Stance:
    """式で決めた構え（補正なし）"""
    R: float           # 腫瘍のてっぺんの高さ
    r: float           # 半径
    Z: float           # ロール軸の高さ（皮膚から）
    roll: float        # ゲル指のロール角 [度]
    roll_pad: float    # パッド指のロール角 [度]
    s: float           # ゲル指のスライド
    s_pad: float       # パッド指のスライド
    shift: float       # アームで横（ゲル指側+）にずらす量
    gel_offset: float  # 伸ばした状態のゲル中心を、腫瘍中心から指先側に置く量 (r＋r_g)·sinθ ＋ A(1−cosθ)
    theta: float       # ゲル指の屈曲1の止まる角度 [度]（予測）
    theta_pad: float   # パッド指の屈曲1の止まる角度 [度]（予測）
    h_c: float         # ゲルの接点の高さ
    gel_low: float     # 止まったときのゲルの一番下の高さ（予測。負なら皮膚に押し込む深さ）
    ok: bool           # この構えでつまめる見込みがあるか（すき間・スライド・押し込みの上限をすべて満たす）


def _gel_offset(r, th, hand: HandConfig):
    """θ 曲げて当たるとき、伸ばした状態のゲル中心を腫瘍中心より指先側に置く量"""
    return (r + hand.r_g) * math.sin(th) + hand.A * (1 - math.cos(th))


def _boundary(pts, step=1.0):
    """凸多角形の頂点 → 周上の点（step [mm] おき）"""
    pts = np.asarray(pts, float)
    out = []
    for p, q in zip(pts, np.roll(pts, -1, axis=0)):
        n = max(1, int(math.ceil(np.linalg.norm(q - p) / step)))
        out.append(p + (q - p) * np.arange(n)[:, None] / n)
    return np.concatenate(out)


class _Finger:
    """断面（指先側から見た面）での片方の指。座標は u＝外向き（ロール軸から）、w＝上。
    ロール α（内側が+）、屈曲1の角度 θ（指先が下がる分 A·sinθ だけ下にずらす）で、腫瘍中心からの位置に直す"""

    def __init__(self, hand: HandConfig, gel: bool):
        sgn = 1 if gel else -1
        ax = hand.roll_axis_x
        to_uw = lambda pts: np.array([[sgn * x - ax, z - hand.roll_axis_z] for x, z in pts])  # noqa: E731
        if gel:
            body = to_uw(hand.gel_outline)
            gx0, gx1 = hand.gel_x
            zf, zg = hand.window_face_z, hand.window_face_z - hand.gel_t
            self.gel_box = to_uw([(gx0, zf), (gx0, zg), (gx1, zg), (gx1, zf)])
            self.face = (hand.marker_center[0] - ax, -hand.r_g)            # ゲル中心の (u, w)
            self.half = (hand.gel_x[1] - hand.gel_x[0]) / 2
            self.all = np.vstack([body, self.gel_box])
        else:
            body = to_uw(hand.pad_outline)
            self.gel_box = None
            self.face = (-(hand.pad_center[0]) - ax, hand.pad_face_z - hand.roll_axis_z)
            self.all = body
        self.body = _boundary(body)
        self.all_b = _boundary(_convex(self.all))
        self.A = hand.A

    def place(self, R, r, Z, roll):
        """ロール roll [度] で面の中心を腫瘍（半径 r の球）に当てる置き方。
        戻り値：(ロール軸の外向きの位置, sinθ, 世界への変換関数)。届かないとき None"""
        a = math.radians(roll)
        ca, sa = math.cos(a), math.sin(a)
        h_c = R - r * (1 - ca)                       # 接点の高さ
        fu, fw = self.face
        L = (Z - h_c - fu * sa) / ca                 # ロール軸 → 面（曲げた分を含む）の距離
        sth = (L + fw) / self.A                      # fw＝−(ロール軸 → 面) なので L + fw ＝ A·sinθ
        axis = r * sa + L * sa - fu * ca             # ロール軸の外向きの位置（腫瘍中心から）
        dw = -self.A * sth

        def world(pts):                              # (u, w) → (外向き, 高さ)
            u, w = pts[:, 0], pts[:, 1] + dw
            return np.stack([axis + u * ca + w * sa, Z - u * sa + w * ca], axis=1)
        return axis, sth, world, h_c


def _convex(pts):
    P = sorted(set(map(tuple, np.round(np.asarray(pts, float), 3))))
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])  # noqa: E731
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


_FINGERS = {}


def _fingers(hand):
    key = id(hand)
    if key not in _FINGERS:
        _FINGERS[key] = (_Finger(hand, True), _Finger(hand, False))
    return _FINGERS[key]


def sphere_formula(R, r, hand: HandConfig = DEFAULT_HAND, bl: BaselineConfig = DEFAULT_BASELINE) -> Stance:
    """球の式（2本でつまむ）。腫瘍を半径 r・てっぺんの高さ R の球とみなし、ゲル中心を腫瘍に当てる構えを決める。

    ロール角はゲル指・パッド指で別々に、断面（指先側から見た面）の幾何で選ぶ。高さ Z は固定。
      1. ゲル指：ロール α でゲル中心を接点（腫瘍中心から α の向き）に当てる。届くための曲げ角 θ、
         ゲルの一番下の高さ（断面方向の縁 ＋ 曲げで指先側の縁が下がる分 9·sinθ·cosα）、センサの枠・指の本体と皮膚・腫瘍のすき間を見る
      2. パッド指：ロール β でパッド面の中心を接点に当てる。皮膚への押し込み・ゲル指とのすき間・スライドの範囲を見る
      3. 選び方：ゲルが皮膚に触れない（一番下 ≥ min_gel_low）α があれば、roll_ref（45°）に一番近いもの。
         なければ、ゲルの一番下が一番高い α（皮膚への押し込みが一番浅い。max_indent まで）。β は条件を満たす中で roll_ref に一番近いもの
    楕円体との違い・めり込みは強化学習の補正に任せる。
    """
    fg, fp = _fingers(hand)
    Z = bl.Z
    cz = R - r
    lo_a, hi_a = bl.roll_gel_range
    lo_b, hi_b = bl.roll_pad_range
    st = bl.roll_step
    ref = bl.roll_ref

    def gel_cand(a):
        axis, sth, world, h_c = fg.place(R, r, Z, a)
        if not (math.sin(math.radians(1.0)) <= sth <= math.sin(math.radians(bl.max_theta_gel))):
            return None
        ca = math.cos(math.radians(a))
        low = world(fg.gel_box)[:, 1].min() - (hand.gel_y[1] - hand.gel_y[0]) / 2 * sth * ca
        body = world(fg.body)
        clear = min(body[:, 1].min() - hand.frame_tip * sth * ca,
                    np.hypot(body[:, 0] - 0.0, body[:, 1] - cz).min() - r)  # 枠・本体と皮膚・腫瘍
        # 腫瘍は外向き座標で中心 0。枠のすき間は腫瘍の断面（一番太い円）で見る
        if clear < bl.min_frame_clear or low < -bl.max_indent:
            return None
        return dict(a=a, axis=axis, sth=sth, low=low, h_c=h_c, pts=world(fg.all_b))

    def pad_ok(g, b):
        axis, sth, world, _ = fp.place(R, r, Z, b)
        if not (math.sin(math.radians(1.0)) <= sth <= math.sin(math.radians(bl.max_theta_pad))):
            return None
        pts = world(fp.all_b)
        if pts[:, 1].min() < -bl.max_indent_pad:
            return None
        s_g = g["axis"] - hand.roll_axis_x
        s_p = axis - hand.roll_axis_x + bl.pad_extra_slide
        lack = min(0.0, s_g - hand.slide_min)
        if s_g > hand.slide_max or not (hand.slide_min - 0.5 <= s_p + lack <= hand.slide_max):
            return None
        gp = g["pts"].copy()
        pp = pts.copy()
        pp[:, 0] = -pp[:, 0]                          # パッド指は反対側（外向き＝−x）
        d = np.sqrt(((gp[:, None, :] - pp[None, :, :]) ** 2).sum(-1)).min()
        if d < bl.min_finger_gap:
            return None
        return dict(b=b, sth=sth, s_g=s_g, s_p=s_p)

    gels = [g for g in (gel_cand(a) for a in np.arange(lo_a, hi_a + 1e-9, st)) if g is not None]
    dry = sorted([g for g in gels if g["low"] >= bl.min_gel_low], key=lambda g: abs(g["a"] - ref))
    wet = sorted([g for g in gels if g["low"] < bl.min_gel_low], key=lambda g: -g["low"])
    bs = sorted(np.arange(lo_b, hi_b + 1e-9, st), key=lambda b: abs(b - ref))
    for g in dry + wet:
        for b in bs:
            p = pad_ok(g, b)
            if p is not None:
                th = math.asin(g["sth"])
                return Stance(R=R, r=r, Z=Z, roll=float(g["a"]), roll_pad=float(b), s=p["s_g"], s_pad=p["s_p"],
                              shift=0.0, gel_offset=_gel_offset(r, th, hand), theta=math.degrees(th),
                              theta_pad=math.degrees(math.asin(p["sth"])), h_c=g["h_c"], gel_low=float(g["low"]),
                              ok=True)
    # どの組み合わせも条件を満たさない：45°・45°の構えを返す（ok=False。学習の腫瘍からは外す）
    axis, sth, world, h_c = fg.place(R, r, Z, ref)
    axp, sthp, _, _ = fp.place(R, r, Z, ref)
    sth_c = min(1.0, max(0.0, sth))
    th = math.asin(sth_c)
    low = world(fg.gel_box)[:, 1].min()
    return Stance(R=R, r=r, Z=Z, roll=ref, roll_pad=ref, s=axis - hand.roll_axis_x,
                  s_pad=axp - hand.roll_axis_x + bl.pad_extra_slide, shift=0.0, gel_offset=_gel_offset(r, th, hand),
                  theta=math.degrees(th), theta_pad=math.degrees(math.asin(min(1.0, max(0.0, sthp)))), h_c=h_c,
                  gel_low=float(low), ok=False)


@dataclass
class Pose:
    pos: np.ndarray    # ハンド原点の位置 [mm, 世界]
    quat: np.ndarray   # ハンドの向き
    slide: float       # ゲル指のスライド [mm]
    slide_pad: float   # パッド指のスライド [mm]
    roll: float        # ゲル指のロール [度]
    roll_pad: float    # パッド指のロール [度]


@dataclass
class Placement:
    """構え＋補正を「ハンドをどこに置くか」の数値にしたもの（MuJoCo なし。実機の 統合/grasp.py も使う）。
    基準点＝ハンドの中心線（CAD x＝0）上の、ゲル中心の長さ位置・ロール軸の高さの点（CAD: x=0, y=ゲル中心, z=ロール軸）"""
    lateral: float     # 基準点を腫瘍の中心から ゲル指側（パッド指 → ゲル指の向き）へ置く量 [mm]
    forward: float     # 同じく 指先側へ置く量 [mm]
    height: float      # ロール軸の高さ（皮膚から）[mm]
    slide: float       # ゲル指のスライド [mm]（CAD の位置から外向き）
    slide_pad: float   # パッド指のスライド [mm]
    roll: float        # ゲル指のロール [度]（0 でゲルが真下、内側に倒すのが+）
    roll_pad: float    # パッド指のロール [度]


def placement(sr: Stance, act=(0.0, 0.0, 0.0, 0.0, 0.0), hand: HandConfig = DEFAULT_HAND) -> Placement:
    """式の構え sr ＋補正 act=(dx: 指先側+, dy: ゲル指側+, dz: 上+, droll_gel: 度, droll_pad: 度) → ハンドの置き方。

    スライドの下限 slide_min（実機の内側の限界、CAD の位置より5mm外）より式のスライド s が小さいときは、
    ゲル指を下限に置き、足りない分 lack だけハンドをパッド指側へずらす。パッド指のスライドも lack だけ減らすので、
    2本の指の位置は式どおりになる（パッド指も下限に当たるときは、その分だけ外に開いたままになる）。
    """
    dx_a, dy_a, dz_a, droll, droll_pad = act
    lack = min(0.0, sr.s - hand.slide_min)
    clip = lambda v: min(hand.slide_max, max(hand.slide_min, v))  # noqa: E731
    return Placement(lateral=sr.shift + lack + dy_a, forward=sr.gel_offset + dx_a, height=sr.Z + dz_a,
                     slide=clip(sr.s - lack), slide_pad=clip(sr.s_pad + lack), roll=sr.roll + droll,
                     roll_pad=sr.roll_pad + droll_pad)


def hand_pose(sr: Stance, act=(0.0, 0.0, 0.0, 0.0, 0.0), center=(0.0, 0.0), yaw=0.0,
              hand: HandConfig = DEFAULT_HAND) -> Pose:
    """式の構え sr ＋補正 act をシミュレーションのハンドの姿勢にする（置き方は placement）。

    基準点（CAD: x=0, y=ゲル中心, z=ロール軸）を、腫瘍の中心 center から指先側へ forward、横へ lateral、高さ height に置く。
    ハンドは傾けない（向きは z 軸まわりの yaw [度] だけ）。
    center と yaw は「推定した」中心と短軸の向き（位置のずれ・向きの誤差を入れるときに使う。腫瘍は原点・向き0）。
    """
    import mujoco      # ここだけ MuJoCo を使う（式だけなら MuJoCo なしで import できるように。実機の 統合/ から使う）
    p = placement(sr, act, hand)
    t = math.radians(yaw)
    Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    p_cad = np.array([0.0, hand.marker_center[1], hand.roll_axis_z])
    target = np.array([center[0], center[1], 0.0]) + Rz @ np.array([p.lateral, -p.forward, p.height])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, Rz.ravel())
    return Pose(target - Rz @ p_cad, quat, p.slide, p.slide_pad, p.roll, p.roll_pad)
