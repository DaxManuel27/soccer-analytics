"""The two panels beside the 2D map: a scoreboard and the xT and EPV charts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLOURS = {"team 0": "#00BFFF", "team 1": "#FF1493", "referee": "#FFD700", "ball": "#FFFFFF"}
DARK, GREY = "#14181d", "#9aa4ae"


def scoreboard(now, w, h):
    """Possession, passes, xT and EPV at this moment."""
    img = Image.new("RGB", (w, h), DARK)
    pen = ImageDraw.Draw(img)

    def write(x, y, text, size, colour):
        pen.text((x * w, y * h), text, colour, ImageFont.load_default(size * w / 480), anchor="mm")

    share = now["possession 0"] / 100 if now.team else 0.5
    live = [f"{100 * now[k]:.1f}%" if now[k] == now[k] else "-" for k in ("xt", "epv")]
    rows = [("Possession", [f"{now[f'possession {t}']:.0f}%" for t in (0, 1)]),
            ("Passes", [str(now[f"passes {t}"]) for t in (0, 1)]),
            ("xT now", [live[0] if now.team == f"team {t}" else "-" for t in (0, 1)]),
            ("EPV now", [live[1] if now.team == f"team {t}" else "-" for t in (0, 1)])]
    for t, x in ((0, .2), (1, .8)):
        write(x, .09, f"Team {t + 1}", 30, COLOURS[f"team {t}"])
        if now.team == f"team {t}":
            write(x, .15, "on the ball", 18, GREY)
    pen.rectangle((.06 * w, .21 * h, .94 * w, .24 * h), COLOURS["team 1"])
    pen.rectangle((.06 * w, .21 * h, (.06 + .88 * share) * w, .24 * h), COLOURS["team 0"])
    for i, (label, values) in enumerate(rows):
        y = .35 + .17 * i
        write(.5, y, label, 22, GREY)
        for x, v in zip((.2, .8), values):
            write(x, y, v, 38, "white")
    return np.array(img)[:, :, ::-1]


def charts(stats, w, h, fps):
    """Draw both charts once. Returns a function that shows them up to a given frame."""
    fig, axes = plt.subplots(2, 1, figsize=(w / 100, h / 100), dpi=100, facecolor=DARK)
    seconds = stats.index / fps
    for ax, key, title in zip(axes, ("xt", "epv"), ("xT (%)", "EPV (%)")):
        for team in ("team 0", "team 1"):
            value = 100 * stats[key].where(stats.team == team)
            ax.plot(seconds, value, color=COLOURS[team], lw=2.5)
            ax.fill_between(seconds, 0, value, color=COLOURS[team], alpha=.25, lw=0)
        ax.set_title(title, color="white", loc="left", size=14)
        ax.set(facecolor=DARK, xlim=(0, seconds[-1]), ylim=(0, None))
        ax.tick_params(colors=GREY, labelsize=11, length=0)
        ax.grid(axis="y", color="#2c333b")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    axes[1].set_xlabel("Seconds", color=GREY, size=12)
    fig.tight_layout(pad=1.5)
    fig.canvas.draw()
    full = np.asarray(fig.canvas.buffer_rgba())[:, :, 2::-1].copy()
    boxes = [ax.get_window_extent() for ax in axes]
    plt.close(fig)
    dark = [int(DARK[i:i + 2], 16) for i in (5, 3, 1)]

    def up_to(n):
        img = full.copy()
        for b in boxes:
            x = int(b.x0 + b.width * n / max(1, len(stats) - 1))
            img[h - int(b.y1):h - int(b.y0), x + 1:int(b.x1) + 1] = dark
        return img
    return up_to
