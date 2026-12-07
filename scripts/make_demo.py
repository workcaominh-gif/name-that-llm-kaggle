"""Render media/demo.mp4 (+ GIF) from the real result files in docs/ and results/. No invented numbers.

Usage: python scripts/make_demo.py   (needs numpy, matplotlib, ffmpeg on PATH)
"""
import csv, json, os, re, subprocess
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(ROOT, "results/cv_vs_lb.csv"))))
cv = [(r["what"], float(r["score"])) for r in rows if r["kind"].startswith(("own CV", "reference")) and "overfit" not in r["what"]]
lb = {r["what"]: r["score"] for r in rows if r["kind"] == "public leaderboard"}
goal = float([r for r in rows if r["kind"] == "target"][0]["score"])
# per-label recall: flat LR (A_scores.txt) vs LightGBM slm+style+probes (TREE_RESULTS.md)
A = json.loads(open(os.path.join(ROOT, "results/A_scores.txt")).read().split("\n", 1)[1])["per_label_recall"]
tr = open(os.path.join(ROOT, "docs/TREE_RESULTS.md")).read().split("## Per-label recall")[1].split("##")[0]
G = {m[0]: float(m[2]) for m in re.findall(r"\| ([\w.\-]+) \| ([\d.]+) \| ([\d.]+) \|", tr)}
labs = sorted(A)
BG, FG, C1, C2, C3 = "#101820", "#f2f2f2", "#4cc9f0", "#f72585", "#ffd166"
W, H, FPS = 1280, 720, 12
os.makedirs(os.path.join(ROOT, "media"), exist_ok=True)
out = os.path.join(ROOT, "media/demo.mp4")
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS),
                       "-i", "-", "-vcodec", "libx264", "-crf", "28", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)

def new():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG); return fig

def push(fig):
    fig.canvas.draw(); ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes()); plt.close(fig)

def text(fig, x, y, s, size=18, color=FG, ha="left", weight="normal"):
    fig.text(x, y, s, fontsize=size, color=color, ha=ha, va="center", weight=weight, family="monospace")

# scene 1: pipeline (real stage names from the docs)
steps = ["train.csv\n2,699 passages\n18 labels", "style + typography\nfeatures", "per-label LoRA\nSmolLM2-135M NLL", "20 HF probe\nclassifiers", "LR / LightGBM\nprompt-grouped CV",
         "public-stack fork\n(others' adapters)\n-> Kaggle LB"]
for f in range(FPS * 6):
    fig = new(); text(fig, .5, .9, "Name That LLM: which of 18 LLMs wrote this paragraph?", 24, ha="center", weight="bold")
    k = min(len(steps), 1 + f // (FPS))
    for i in range(k):
        x = .09 + i * .165
        fig.patches.append(plt.Rectangle((x - .075, .38), .15, .26, transform=fig.transFigure, fc="#1b2a38", ec=C1 if i < 5 else C3, lw=2))
        text(fig, x, .51, steps[i], 11, ha="center")
        if i: fig.text(x - .09, .51, ">", color=FG, fontsize=22, ha="center", va="center")
    text(fig, .5, .2, "own CV: steps 1-5 (this repo)    leaderboard: step 6 (rerun of public stack)", 14, ha="center", color="#aaaaaa")
    push(fig)

# scene 2: CV bars growing
for f in range(FPS * 8):
    t = min(1, f / (FPS * 5)); fig = new(); ax = fig.add_axes([.36, .12, .6, .72], facecolor=BG)
    names = [n for n, _ in cv]; vals = [v * t for _, v in cv]
    ax.barh(range(len(cv)), vals, color=[C3 if i == 0 else C1 for i in range(len(cv))]); ax.set_yticks(range(len(cv))); ax.set_yticklabels(names, color=FG, fontsize=10)
    ax.invert_yaxis(); ax.set_xlim(0, .8); ax.tick_params(colors=FG); [s.set_color("#555") for s in ax.spines.values()]
    for i, (_, v) in enumerate(cv): ax.text(v * t + .01, i, f"{v * t:.3f}" if t >= 1 else "", color=FG, va="center", fontsize=11)
    ax.axvline(goal, color=C2, ls="--"); ax.text(goal - .005, len(cv) - .6, "goal 0.79", color=C2, ha="right", fontsize=11)
    text(fig, .5, .93, "Our own features, 5-fold CV grouped by prompt (balanced accuracy)", 20, ha="center", weight="bold"); push(fig)

# scene 3: per-label recall
for f in range(FPS * 7):
    t = min(1, f / (FPS * 3)); fig = new(); ax = fig.add_axes([.07, .26, .9, .6], facecolor=BG); x = np.arange(len(labs))
    ax.bar(x - .2, [A[l] * t for l in labs], .4, color=C1, label="flat LR on SLM NLL (0.458)"); ax.bar(x + .2, [G[l] * t for l in labs], .4, color=C2, label="LightGBM slm+style+probes (0.493)")
    ax.set_xticks(x); ax.set_xticklabels(labs, rotation=60, ha="right", color=FG, fontsize=9); ax.tick_params(colors=FG); ax.set_ylim(0, 1)
    [s.set_color("#555") for s in ax.spines.values()]; ax.legend(facecolor=BG, labelcolor=FG, edgecolor="#555")
    text(fig, .5, .94, "Per-label recall: GLM and fable stay the hardest classes", 20, ha="center", weight="bold"); push(fig)

# scene 4: LB
items = [("public-stack fork (sub 59100323)", float(lb["public-stack fork 'base' (sub 59100323)"])), ("v4 slim stack + exact-LM", float(lb["v4 (slim stack + exact-LM + Kimi stage)"])), ("goal", goal)]
for f in range(FPS * 7):
    t = min(1, f / (FPS * 3)); fig = new(); ax = fig.add_axes([.3, .15, .62, .65], facecolor=BG)
    ax.barh(range(3), [v * t for _, v in items], color=[C1, C1, C2]); ax.set_yticks(range(3)); ax.set_yticklabels([n for n, _ in items], color=FG, fontsize=13)
    ax.invert_yaxis(); ax.set_xlim(.5, .82); ax.tick_params(colors=FG); [s.set_color("#555") for s in ax.spines.values()]
    for i, (_, v) in enumerate(items): ax.text(v * t + .003, i, f"{v:.3f}" if t >= 1 else "", color=FG, va="center", fontsize=14)
    text(fig, .5, .92, "Public leaderboard", 22, ha="center", weight="bold")
    text(fig, .5, .06, "later reruns (v2, v7, base-v8): score not shown in the logs", 13, ha="center", color="#aaaaaa"); push(fig)
ff.stdin.close(); ff.wait()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out, "-vf", "fps=6,scale=560:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse", os.path.join(ROOT, "media/demo.gif")], check=True)
print("wrote", out)
