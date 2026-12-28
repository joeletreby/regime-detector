from pathlib import Path

import pandas as pd
from style import AQUA, BLUE, GREY, ORANGE, plt

R = Path(__file__).parents[1] / "results"
d = pd.read_csv(R / "scores.csv"); e = pd.read_csv(R / "example.csv")
fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for a, tails, title in zip(ax, ("normal", "fat"), ("Normal returns: the model usually wins", "Fat tails: the simple rule wins")):
    for m, c in [("HMM", BLUE), ("5-day volatility", ORANGE), ("20-day volatility", AQUA)]:
        g = d[(d.tails == tails) & (d.method == m)]
        a.plot(g.stress_vol * 100, g.accuracy * 100, color=c, marker="o", ms=4, label=m)
    a.set_title(title); a.set_xlabel("Daily volatility in stress (%), calm is 1%")
ax[0].set_ylabel("Balanced accuracy (%), 50 is guessing"); ax[1].legend(loc="lower right")
fig.tight_layout(); fig.savefig(R / "scores.png")
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.fill_between(e.day, 0, e.stressed * 100, step="mid", color=GREY, alpha=.3, lw=0, label="Truly stressed")
ax.plot(e.day, e.probability * 100, color=BLUE, lw=1.2, label="Model's probability, using past days only")
ax.set_title("One simulated market the model had not seen"); ax.set_xlabel("Day"); ax.set_ylabel("%"); ax.set_ylim(0, 125); ax.legend(loc="upper right", ncol=2)
fig.tight_layout(); fig.savefig(R / "example.png")
