import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = json.load(open("results.json"))
os.makedirs("figs", exist_ok=True)

BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8782"
INK, MUTED, GRID = "#111111", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
                     "figure.dpi": 200})
THR = D["thresholds"]["forget_train_top1_max"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figs/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"figs/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote figs/" + name + ".{png,pdf}")


# ---- 1. main comparison -------------------------------------------------
rows = D["main"]
short = ["Expert\nResNet-50", "Shadow\n(oracle)", "MobileNetV2\nplain KD", "MobileNetV2\nselective KD"]
x = np.arange(len(rows)); w = 0.38
fig, ax = plt.subplots(figsize=(6.6, 2.9))
b1 = ax.bar(x - w/2, [r[2] for r in rows], w, color=BLUE, label="Retain identities - test top-1")
b2 = ax.bar(x + w/2, [r[5] for r in rows], w, color=ORANGE, label="Forget identities - train photos (memorisation)")
for b in (b1, b2):
    ax.bar_label(b, fmt="%.1f", padding=2, fontsize=7.5, color=INK)
ax.axhline(THR, color=AQUA, ls=":", lw=1.4, label=f"forget threshold ({THR}%)")
ax.set_xticks(x, short, fontsize=8)
ax.set_ylabel("Top-1 accuracy (%)"); ax.set_ylim(0, 62)
ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
save(fig, "main")

# ---- 2. training curves -------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4))
for (lab, h), col, ls in zip(D["history"].items(), (GREY, BLUE), ("--", "-")):
    ep = [r[0] for r in h]
    axes[0].plot(ep, [r[1] for r in h], ls, color=col, lw=1.8, marker="o", ms=3.5, label=lab)
    axes[1].plot(ep, [r[2] for r in h], ls, color=(GREY if col == GREY else ORANGE), lw=1.8, marker="o", ms=3.5, label=lab)
axes[0].set_title("Retain identities - val top-1 (%)", fontsize=9, color=INK)
axes[1].set_title("Forget identities - val top-1 (%)", fontsize=9, color=INK)
axes[1].set_ylim(-0.6, 6)
for a in axes:
    a.set_xlabel("epoch"); a.set_xticks([1, 2, 3, 4, 5]); a.legend(frameon=False, fontsize=7.5)
save(fig, "curves")

# ---- 3. ablations -------------------------------------------------------
ab = D["ablations"]
fig, ax = plt.subplots(figsize=(6.6, 2.9))
x = np.arange(len(ab)); w = 0.38
cols = [BLUE if r[0] not in ("KD", "SKD") else "#1b4f8c" for r in ab]
b1 = ax.bar(x - w/2, [r[2] for r in ab], w, color=cols, label="Retain - test top-1")
b2 = ax.bar(x + w/2, [r[5] for r in ab], w, color=ORANGE, label="Forget - train photos")
for b in (b1, b2):
    ax.bar_label(b, fmt="%.1f", padding=2, fontsize=7, color=INK)
ax.axhline(THR, color=AQUA, ls=":", lw=1.4)
ax.set_xticks(x, [f"{r[0]}\n{r[7]} ep" for r in ab], fontsize=7.5)
ax.set_ylabel("Top-1 (%)"); ax.set_ylim(0, 20)
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
save(fig, "ablations")

# ---- 4. post-hoc --------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 2.5))
SEC_PER_STEP = {"full": 20.06 / 10, "replay10": 36.61 / 10}
for tag, ls, col in (("full", "-", ORANGE), ("replay10", "--", AQUA)):
    tr = D["posthoc"][tag]["trace"]
    t = [p[0] * SEC_PER_STEP[tag] for p in tr]
    ax.plot(t, [p[1] for p in tr], ls, color=col, lw=1.8, marker="o", ms=3.5,
            label=f"forget-train top-1 ({tag})")
    ax.plot(t, [p[2] for p in tr], ls, color=BLUE, lw=1.4, marker="s", ms=3,
            alpha=0.75 if tag == "full" else 0.45, label=f"retain-val top-1 ({tag})")
ax.axhline(THR, color=MUTED, ls=":", lw=1.1)
ax.set_xlabel("GPU seconds of post-hoc fine-tuning"); ax.set_ylabel("Top-1 (%)")
ax.legend(frameon=False, fontsize=7, ncol=2)
save(fig, "posthoc")

# ---- 5. privacy ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
mia = D["privacy"]["mia"]; oracle = D["privacy"]["oracle_auc"]
y = np.arange(len(mia))
colr = [ORANGE, GREY, ORANGE, AQUA]
axes[0].barh(y, [m[1] for m in mia], color=colr)
axes[0].axvline(0.5, color=MUTED, ls=":", lw=1.1)
axes[0].axvline(oracle, color=BLUE, ls="--", lw=1.4, label=f"oracle {oracle:.3f}")
axes[0].set_yticks(y, ["Expert", "Shadow", "plain KD", "selective KD"], fontsize=7.5)
axes[0].set_xlim(0.45, 0.70); axes[0].set_xlabel("membership-inference AUC (forget ids)", fontsize=8)
axes[0].legend(frameon=False, fontsize=7); axes[0].grid(axis="x"); axes[0].grid(axis="y", visible=False)
for (lab, c), col, ls in zip(D["privacy"]["relearn"].items(), (GREY, ORANGE, AQUA), ("-.", "--", "-")):
    axes[1].plot([p[0] for p in c], [p[1] for p in c], ls, color=col, lw=1.8, marker="o", ms=3.5,
                 label=lab.replace("Student MV2 - ", ""))
axes[1].set_xlabel("fine-tuning steps on 25 forget photos", fontsize=8)
axes[1].set_ylabel("forget-test top-1 (%)", fontsize=8); axes[1].set_ylim(-1.5, 24)
axes[1].legend(frameon=False, fontsize=7)
save(fig, "privacy")
print("all figures written")
