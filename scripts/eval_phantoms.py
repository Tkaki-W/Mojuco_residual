"""卒論で評価する腫瘍（実機のファントムと同じ形）ごとに、学習前（球の式だけ）と学習後（強化学習の補正あり）の成功率を比べる。
3つの組（φ25 で埋没率を変える、埋没50% で直径を変える、φ20 で細長さを変える）を横に並べた図にする。

  python scripts/eval_phantoms.py                # TrainConfig.name の run の final.zip と比べる
  python scripts/eval_phantoms.py --name run12   # ほかの run
  python scripts/eval_phantoms.py --base-only    # 方策なし（学習前だけ）
出力：results/<name>/phantoms.csv（腫瘍ごとのまとめ）・phantoms_trials.csv（1回ごとの記録）・phantoms.md・phantoms.png
      csv は Excel でそのまま開ける（UTF-8 BOM つき）
各形を n 回（位置のずれ・向きの誤差・深度ノイズ・摩擦は学習と同じ乱数、seed 30000〜）で構えて閉じる。
成功の判定は学習と同じ（圧力中心がゲル中心から1mm 以内、禁止の接触なし、パッド指が腫瘍に触れている）。
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = "Yu Gothic"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hand_sim.config import TRAIN as C  # noqa: E402
from hand_sim.env import GraspEnv  # noqa: E402
from hand_sim.grasp import Tumor  # noqa: E402
from hand_sim.observation import ACT_SCALE  # noqa: E402

# 比べる3つの組。(図の題, 横軸の名前, [(横軸の目盛り, 短軸の直径, 埋没率, 長径／短径, 縦の半径／短軸の半径), ...])
# 球は 長径／短径＝1、縦＝1。φ25 の埋没50%の型は実測48%。楕円の縦の半径は仮に短軸と同じ
GROUPS = [
    ("φ25 の埋没率", "埋没率", [("25%", 25, 0.25, 1.0, 1.0), ("50%", 25, 0.48, 1.0, 1.0), ("75%", 25, 0.75, 1.0, 1.0)]),
    ("埋没50% の直径", "直径", [("φ20", 20, 0.50, 1.0, 1.0), ("φ25", 25, 0.48, 1.0, 1.0), ("φ30", 30, 0.50, 1.0, 1.0)]),
    ("φ20・埋没50% の細長さ", "長径／短径", [("1", 20, 0.50, 1.0, 1.0), ("1.5", 20, 0.50, 1.5, 1.0),
                                       ("2", 20, 0.50, 2.0, 1.0), ("2.5", 20, 0.50, 2.5, 1.0)]),
]


def tumor(d, embed, aspect, height):
    b = d / 2
    a, c = b * aspect, b * height
    return ("sphere" if aspect == 1.0 else "ellipsoid"), Tumor(a, b, c, c * (1 - 2 * embed))


def run(env, model, t, n, log=None, tag=""):
    """成功率とずれの中央値 [mm]。log（リスト）を渡すと1回ごとの結果を足す"""
    res = []
    for i in range(n):
        obs, _ = env.reset(seed=30_000 + i, options={"tumor": t})
        a = np.zeros(len(ACT_SCALE), np.float32) if model is None else model.predict(obs, deterministic=True)[0]
        info = env.step(a)[4]
        res.append((info["success"], info["cop_dist"]))
        if log is not None:
            log.append({**tag, "回": i, "成功": int(info["success"]), "ずれ[mm]": round(float(info["cop_dist"]), 3),
                        "禁止の接触": int(info["forbidden"]), "空振り": int(info["miss"]),
                        "パッド指が届かない": int(info["pad_miss"]),
                        "ロール ゲル指[度]": env.sr.roll, "ロール パッド指[度]": env.sr.roll_pad})
    r = np.array(res, float)
    return r[:, 0].mean(), float(np.median(r[:, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=C.name)
    ap.add_argument("--n", type=int, default=50, help="形ごとの回数")
    ap.add_argument("--base-only", action="store_true")
    a = ap.parse_args()
    out = ROOT / "results" / a.name
    out.mkdir(parents=True, exist_ok=True)
    model = None
    if not a.base_only:
        from stable_baselines3 import PPO
        model = PPO.load(out / "final", device="cpu")
    env = GraspEnv()
    rows, cache, trials = [], {}, []
    for title, _, items in GROUPS:
        for tick, d, e, k, h in items:
            if (d, e, k, h) not in cache:          # 同じ腫瘍が2つの組に出るときは1回だけ計算する
                t = tumor(d, e, k, h)
                info = {"直径": d, "埋没率": e, "長径／短径": k, "縦／短軸": h}
                r = dict(zip(("学習前 成功率", "学習前 ずれ中央値"), run(env, None, t, a.n, trials, {**info, "補正": "学習前"})))
                if model is not None:
                    r.update(zip(("学習後 成功率", "学習後 ずれ中央値"),
                                 run(env, model, t, a.n, trials, {**info, "補正": "学習後"})))
                cache[(d, e, k, h)] = r
            rows.append({"組": title, "腫瘍": tick, **cache[(d, e, k, h)]})
            print({kk: (v if isinstance(v, str) else round(float(v), 2)) for kk, v in rows[-1].items()})

    keys = list(rows[0])
    with open(out / "phantoms.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    with open(out / "phantoms_trials.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(trials[0]))
        w.writeheader()
        w.writerows(trials)
    fmt = lambda v: v if isinstance(v, str) else f"{v:.2f}"  # noqa: E731
    md = [f"評価用の腫瘍（各{a.n}回、乱数あり）。ずれの単位 mm\n",
          "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in rows]
    (out / "phantoms.md").write_text("\n".join(md), encoding="utf-8")

    # 組ごとに1枚。横軸の目盛りごとに 学習前・学習後 の棒を並べる（eval.py の右の図と同じ形）
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(4.2 * len(GROUPS), 3.8), sharey=True,
                             gridspec_kw={"width_ratios": [len(g[2]) for g in GROUPS]})
    for ax, (title, xlabel, items) in zip(axes, GROUPS):
        rs = [r for r in rows if r["組"] == title]
        x = np.arange(len(rs))
        ax.bar(x - 0.2, [r["学習前 成功率"] for r in rs], 0.4, color="C0", label="学習前（球の式だけ）")
        if model is not None:
            ax.bar(x + 0.2, [r["学習後 成功率"] for r in rs], 0.4, color="C1", label="学習後（強化学習の補正あり）")
        ax.set(xticks=x, ylim=(0, 1), xlabel=xlabel, title=title)
        ax.set_xticklabels([r["腫瘍"] for r in rs])
    axes[0].set_ylabel("成功率")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"評価用の腫瘍ごとの成功率（各{a.n}回、乱数あり）", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "phantoms.png", dpi=120)
    print("保存:", out / "phantoms.md", out / "phantoms.png")


if __name__ == "__main__":
    main()
