import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
from matplotlib.gridspec import GridSpec
import numpy as np

# Data persistence 
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zetamac_scores.json")

def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return []   # list of {"score": int, "timestamp": ISO-string}

def save_data(records):
    with open(DATA_FILE, "w") as f:
        json.dump(records, f, indent=2)

# Derived helpers
def parse_records(records):
    """Return parallel lists: datetime objects, scores, day-labels."""
    datetimes, scores = [], []
    for r in records:
        datetimes.append(datetime.fromisoformat(r["timestamp"]))
        scores.append(r["score"])
    return datetimes, scores

def daily_averages_by_index(datetimes, scores):
    """Group attempts by calendar day. Returns, per day:
    - the midpoint attempt-index (1-based) to plot the average at
    - the average score
    - the first attempt-index of that day (for drawing a day-boundary line)
    - a short date label
    """
    from collections import defaultdict
    buckets = defaultdict(list)   # date -> list of (index, score)
    for i, (dt, s) in enumerate(zip(datetimes, scores), start=1):
        buckets[dt.date()].append((i, s))

    dates = sorted(buckets)
    mid_idxs, avgs, day_start_idxs, labels = [], [], [], []
    for d in dates:
        idxs = [i for i, _ in buckets[d]]
        vals = [s for _, s in buckets[d]]
        mid_idxs.append(np.mean(idxs))
        avgs.append(np.mean(vals))
        day_start_idxs.append(min(idxs))
        labels.append(d.strftime("%b %d"))
    return mid_idxs, avgs, day_start_idxs, labels

# Plot builder 
DARK_BG   = "#0f1117"
PANEL_BG  = "#1a1d27"
ACCENT    = "#7c6af7"       # violet – every attempt dot
ACCENT2   = "#f7c948"       # gold   – daily-average line
TEXT      = "#e2e4ed"
MUTED     = "#5a5f7a"
GREEN     = "#4ade80"
RED       = "#f87171"

class ZetamacTracker:
    def __init__(self):
        self.records  = load_data()
        self.input_val = ""

        # Figure layout 
        self.fig = plt.figure(figsize=(13, 7.5), facecolor=DARK_BG)
        self.fig.canvas.manager.set_window_title("Zetamac Score Tracker")

        gs = GridSpec(
            3, 3,
            figure=self.fig,
            left=0.07, right=0.97,
            top=0.88,  bottom=0.18,
            hspace=0.45, wspace=0.35
        )

        self.ax_main  = self.fig.add_subplot(gs[:, :2])   # main chart
        self.ax_stats = self.fig.add_subplot(gs[0, 2])    # stats panel (top-right)
        self.ax_hist  = self.fig.add_subplot(gs[1:, 2])   # histogram  (bottom-right)

        for ax in (self.ax_main, self.ax_stats, self.ax_hist):
            ax.set_facecolor(PANEL_BG)
            for spine in ax.spines.values():
                spine.set_edgecolor(MUTED)

        # Widget area 
        ax_box = self.fig.add_axes([0.07, 0.05, 0.18, 0.07])
        ax_btn = self.fig.add_axes([0.27, 0.05, 0.12, 0.07])
        ax_del = self.fig.add_axes([0.41, 0.05, 0.12, 0.07])

        self.textbox = TextBox(ax_box, "", initial="", color=PANEL_BG,
                               hovercolor="#252840", label_pad=0)
        self.textbox.label.set_text("Enter score →")
        self.textbox.label.set_color(MUTED)
        self.textbox.label.set_fontsize(9)
        self.textbox.text_disp.set_color(TEXT)
        self.textbox.text_disp.set_fontsize(13)
        self.textbox.on_submit(self._on_submit)

        self.btn_add = Button(ax_btn, "Add Score", color=ACCENT, hovercolor="#9d8ff9")
        self.btn_add.label.set_color("white")
        self.btn_add.label.set_fontweight("bold")
        self.btn_add.on_clicked(self._on_add)

        self.btn_del = Button(ax_del, "Undo Last", color="#2a2d3e", hovercolor="#3a3d55")
        self.btn_del.label.set_color(MUTED)
        self.btn_del.label.set_fontsize(9)
        self.btn_del.on_clicked(self._on_undo)

        # Status label
        self.status_ax = self.fig.add_axes([0.56, 0.05, 0.41, 0.07])
        self.status_ax.set_axis_off()
        self.status_ax.set_facecolor(DARK_BG)
        self.status_text = self.status_ax.text(
            0.02, 0.5, "Ready — type a score and press Enter or click Add Score",
            color=MUTED, fontsize=9, va="center", transform=self.status_ax.transAxes
        )

        # Title
        self.fig.text(0.07, 0.94, "Zetamac Score Tracker",
                      color=TEXT, fontsize=16, fontweight="bold")

        self.fig.canvas.mpl_connect("close_event", self._on_close)
        self._refresh()
        plt.show()

    # Event handlers
    def _on_submit(self, text):
        self.input_val = text
        self._add_score()

    def _on_add(self, event):
        self.input_val = self.textbox.text
        self._add_score()

    def _add_score(self):
        txt = self.input_val.strip()
        try:
            score = int(txt)
            if not (0 < score < 300):
                raise ValueError
        except ValueError:
            self._set_status("⚠  Enter a whole number between 1 and 299.", RED)
            return

        self.records.append({"score": score, "timestamp": datetime.now().isoformat()})
        save_data(self.records)
        self.textbox.set_val("")
        self.input_val = ""
        self._set_status(f"✓  Score {score} saved!  ({len(self.records)} total attempts)", GREEN)
        self._refresh()

    def _on_undo(self, event):
        if self.records:
            removed = self.records.pop()
            save_data(self.records)
            self._set_status(f"↩  Removed score {removed['score']}.", ACCENT2)
            self._refresh()
        else:
            self._set_status("Nothing to undo.", MUTED)

    def _on_close(self, event):
        save_data(self.records)

    def _set_status(self, msg, color=MUTED):
        self.status_text.set_text(msg)
        self.status_text.set_color(color)
        self.fig.canvas.draw_idle()

    # Drawing 
    def _refresh(self):
        for ax in (self.ax_main, self.ax_stats, self.ax_hist):
            ax.cla()
            ax.set_facecolor(PANEL_BG)
            for spine in ax.spines.values():
                spine.set_edgecolor(MUTED)

        dts, scores = parse_records(self.records)
        self._draw_main(dts, scores)
        self._draw_stats(scores)
        self._draw_hist(scores)
        self.fig.canvas.draw_idle()

    def _draw_main(self, dts, scores):
        ax = self.ax_main
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_title("Score Over Time", color=TEXT, fontsize=10, pad=8, loc="left")
        ax.set_xlabel("Attempt #", color=MUTED, fontsize=8, labelpad=4)
        ax.set_ylabel("Score", color=MUTED, fontsize=8, labelpad=4)
        ax.grid(axis="y", color=MUTED, alpha=0.2, linewidth=0.6)
        ax.grid(axis="x", color=MUTED, alpha=0.1, linewidth=0.4)

        if not dts:
            ax.text(0.5, 0.5, "No scores yet — add your first attempt!",
                    color=MUTED, ha="center", va="center",
                    transform=ax.transAxes, fontsize=11)
            return

        # X-position is simply the attempt index (1, 2, 3, ...) — evenly spaced
        idxs = list(range(1, len(scores) + 1))

        # Scatter – all attempts
        ax.scatter(idxs, scores, color=ACCENT, s=38, zorder=4, alpha=0.85,
                   edgecolors="white", linewidths=0.3, label="Attempt")

        # Thin connecting line through attempts
        ax.plot(idxs, scores, color=ACCENT, alpha=0.25, linewidth=0.8, zorder=3)

        # Day-boundary markers — faint vertical line + date label where a new day starts
        _, dav_vals, day_start_idxs, day_labels = daily_averages_by_index(dts, scores)
        ymin_for_label = min(scores) - (max(scores) - min(scores)) * 0.08 - 1
        for start_idx, label in zip(day_start_idxs, day_labels):
            if start_idx != 1:  # don't clutter the very first attempt
                ax.axvline(start_idx - 0.5, color=MUTED, alpha=0.25,
                          linewidth=0.7, linestyle="--", zorder=1)
            ax.text(start_idx, ymin_for_label, label, color=MUTED, fontsize=7,
                    ha="left", va="top", rotation=0, alpha=0.8)

        # Daily average line, plotted at the midpoint attempt-index of each day
        if len(dts) >= 2:
            dav_idxs, dav_vals, _, _ = daily_averages_by_index(dts, scores)
            ax.plot(dav_idxs, dav_vals, color=ACCENT2, linewidth=2.2,
                    zorder=5, label="Daily avg", marker="D",
                    markersize=5, markerfacecolor=ACCENT2, markeredgewidth=0)

        # Personal best line
        pb = max(scores)
        ax.axhline(pb, color=GREEN, linewidth=0.8, linestyle="--", alpha=0.6, zorder=2)
        ax.text(idxs[-1], pb + 0.5, f" PB {pb}", color=GREEN, fontsize=7.5, va="bottom")

        # Trend line (if enough data)
        if len(scores) >= 3:
            z = np.polyfit(idxs, scores, 1)
            p = np.poly1d(z)
            ax.plot(idxs, p(idxs), color=RED, linewidth=1.2,
                    linestyle=":", alpha=0.7, zorder=3, label="Trend")

        # Force integer ticks on x-axis, spaced sensibly as attempt count grows
        max_ticks = 15
        step = max(1, round(len(idxs) / max_ticks))
        ax.set_xticks(idxs[::step])
        ax.set_xlim(0.5, len(idxs) + 0.5)
        # Leave room below the axis for day labels
        yspan = max(scores) - min(scores)
        ax.set_ylim(min(scores) - yspan * 0.18 - 1, max(scores) + yspan * 0.15 + 2)

        legend = ax.legend(fontsize=7.5, facecolor=PANEL_BG, edgecolor=MUTED,
                           labelcolor=TEXT, loc="upper left")
        ax.yaxis.label.set_color(MUTED)
        ax.xaxis.label.set_color(MUTED)

    def _draw_stats(self, scores):
        ax = self.ax_stats
        ax.set_axis_off()
        ax.set_title("Stats", color=TEXT, fontsize=10, pad=8, loc="left")

        if not scores:
            ax.text(0.5, 0.5, "—", color=MUTED, ha="center", va="center",
                    transform=ax.transAxes)
            return

        arr  = np.array(scores)
        rows = [
            ("Attempts",  f"{len(arr)}"),
            ("Best",      f"{arr.max()}"),
            ("Latest",    f"{arr[-1]}"),
            ("Average",   f"{arr.mean():.1f}"),
            ("Median",    f"{np.median(arr):.1f}"),
            ("Std dev",   f"{arr.std():.1f}"),
        ]
        # Last-7 average
        if len(arr) >= 7:
            rows.append(("Last 7 avg", f"{arr[-7:].mean():.1f}"))

        y = 0.93
        for label, val in rows:
            ax.text(0.08, y, label, color=MUTED,  fontsize=8.5, transform=ax.transAxes, va="top")
            ax.text(0.92, y, val,   color=TEXT,   fontsize=8.5, transform=ax.transAxes,
                    va="top", ha="right", fontweight="bold")
            y -= 0.135

    def _draw_hist(self, scores):
        ax = self.ax_hist
        ax.tick_params(colors=MUTED, labelsize=7)
        ax.set_title("Score Distribution", color=TEXT, fontsize=10, pad=8, loc="left")
        ax.set_xlabel("Score", color=MUTED, fontsize=7.5)
        ax.set_ylabel("Count", color=MUTED, fontsize=7.5)

        if not scores:
            ax.text(0.5, 0.5, "—", color=MUTED, ha="center", va="center",
                    transform=ax.transAxes)
            return

        bins = min(max(5, len(scores) // 3), 20)
        n, edges, patches = ax.hist(scores, bins=bins, color=ACCENT,
                                     alpha=0.75, edgecolor=DARK_BG, linewidth=0.5)
        # Colour best-score bin in gold
        best = max(scores)
        for patch, left_edge, right_edge in zip(patches, edges[:-1], edges[1:]):
            if left_edge <= best <= right_edge:
                patch.set_facecolor(ACCENT2)
                patch.set_alpha(1.0)

        ax.grid(axis="y", color=MUTED, alpha=0.2, linewidth=0.5)

# Entry point
if __name__ == "__main__":
    ZetamacTracker()