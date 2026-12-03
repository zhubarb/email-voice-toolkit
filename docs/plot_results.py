"""Generate the aggregate experiment figure. Requires Matplotlib."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": "#263c36",
    "axes.edgecolor": "#a9b4ae", "text.color": "#182f29", "xtick.color": "#324940",
    "ytick.color": "#324940",
})
green, blue, gray, red = "#167f65", "#3d62a5", "#778782", "#bc5e44"
fig = plt.figure(figsize=(11.0, 6.0), layout="constrained", facecolor="#fafbf8")
grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.14])
training = fig.add_subplot(grid[:, 0])
loss = fig.add_subplot(grid[0, 1])
ratings = fig.add_subplot(grid[1, 1], sharex=loss)
for axis in (training, loss, ratings):
    axis.set_facecolor("#fafbf8")
    axis.grid(axis="y", color="#dce3dd", linewidth=.8)
    axis.set_axisbelow(True)

training.set_title("A  ·  Expanded 14B run", loc="left", fontweight="bold")
training.plot(range(5), [2.956, 1.255, 1.204, 1.255, 1.483],
              color=green, marker="o", lw=2, label="Business validation")
training.plot(range(5), [3.911, 1.804, 1.705, 1.755, 1.988],
              color=blue, marker="o", lw=2, label="Personal validation")
training.plot(range(1, 5), [1.929, 1.593, 1.280, .900],
              color=gray, marker="s", linestyle="--", lw=1.7, label="Training (epoch mean)")
training.axvline(2, color="#778782", lw=1, ls=":", label="Selected epoch")
training.set(xlabel="Epoch", ylabel="Cross-entropy loss", xticks=range(5), ylim=(0.55, 4.18))
training.legend(loc="upper right", frameon=False, fontsize=9)

epochs = [0, 5, 10, 15]
loss.set_title("B  ·  Initial 8B run and blind review", loc="left", fontweight="bold")
loss.plot(epochs, [3.488, 1.449, 3.004, 4.058], color=green, marker="o", lw=2)
loss.set(ylabel="Business validation loss", ylim=(1, 4.48))
loss.tick_params(labelbottom=False)
unchanged, minor, rewrite = [3, 6, 3, 6], [3, 5, 8, 5], [6, 1, 1, 1]
ratings.bar(epochs, unchanged, width=2.5, color=green, label="Send unchanged")
ratings.bar(epochs, minor, bottom=unchanged, width=2.5, color="#a9b9b2", label="Minor edits")
ratings.bar(epochs, rewrite, bottom=[a + b for a, b in zip(unchanged, minor)],
            width=2.5, color=red, label="Rewrite")
ratings.set(xlabel="Epoch", ylabel="Drafts rated (of 12)", xticks=epochs, yticks=[0, 3, 6, 9, 12], ylim=(0, 13))
ratings.set_xticks(epochs, ["Untuned", "5", "10", "15"])
ratings.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, ncol=3, fontsize=8.5)

out = Path(__file__).with_name("loss-and-sendability.png")
fig.savefig(out, dpi=165, facecolor=fig.get_facecolor())
