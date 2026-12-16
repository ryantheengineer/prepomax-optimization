# -*- coding: utf-8 -*-
"""
Live progress window for run_jobs.py.

Read-only: it only looks at files that run_jobs.py, the optimization and
CalculiX already write, so it can't block or slow the jobs. Close the window
whenever you like; nothing else is affected.

Shows:
  - FEA stiffness found at each optimization iteration, against the target
  - the modulus tried at each iteration
  - progress of the FEA run in progress (from CalculiX's .sta file)
  - status of every job in the jobs folder

Run on its own with:   python monitor_jobs.py
run_jobs.py starts it automatically (use --no-monitor there to skip it).
Save one snapshot instead of opening a window:   python monitor_jobs.py --snapshot status.png
"""

import os
import re
import sys
import glob
import time
import argparse
import yaml
import matplotlib
import matplotlib.ticker
import matplotlib.patches

SETUP_CONFIG = "project_config.yaml"
HISTORY_FILENAME = "optimization_history.csv"   # written by optimizeStiffnessAgainstData.py
REFRESH_SECONDS = 5

# Colors (validated default palette; status colors always paired with a text label)
SERIES = "#257de0"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
STATUS_STYLE = {
    "running": ("#257de0", "RUNNING"),
    "done":    ("#0aac23", "DONE"),
    "failed":  ("#dc3c3d", "FAILED"),
    "pending": ("#9c9c9c", "PENDING"),
}


# ---------------------------------------------------------------------------
# Reading job state from disk
# ---------------------------------------------------------------------------
_yaml_cache = {}

def read_job_yaml(job_folder):
    files = glob.glob(os.path.join(job_folder, "*.yaml"))
    if not files:
        return None
    path = files[0]
    try:
        mtime = os.path.getmtime(path)
        cached = _yaml_cache.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        with open(path) as f:
            cfg = yaml.safe_load(f)
        _yaml_cache[path] = (mtime, cfg)
        return cfg
    except Exception:
        return None


def read_history(results_directory):
    """Rows of optimization_history.csv, one per iteration (latest status wins)."""
    path = os.path.join(results_directory or "", HISTORY_FILENAME)
    rows = {}
    try:
        with open(path) as f:
            header = f.readline().strip().split(",")
            for line in f:
                vals = line.strip().split(",")
                if len(vals) != len(header):
                    continue
                r = dict(zip(header, vals))
                rows[int(r["iteration"])] = r
    except Exception:
        return []
    return [rows[k] for k in sorted(rows)]


def _num(x):
    try:
        return float(x)
    except Exception:
        return None


_inp_cache = {}

def step_periods_from_inp(inp_path):
    """Step periods from the *STATIC cards in the .inp (their sum = total analysis time).
    Cached per file version: the .inp only changes once per iteration."""
    try:
        key = (inp_path, os.path.getmtime(inp_path))
    except OSError:
        return []
    if key in _inp_cache:
        return _inp_cache[key]
    periods = []
    try:
        with open(inp_path, errors="replace") as f:
            lines = f.readlines()
        for i, line in enumerate(lines):
            if line.strip().upper().startswith("*STATIC"):
                for nxt in lines[i + 1:i + 4]:
                    s = nxt.strip()
                    if s and not s.startswith("**"):
                        vals = [v.strip() for v in s.split(",")]
                        periods.append(_num(vals[1]) if len(vals) > 1 and _num(vals[1]) else 1.0)
                        break
    except Exception:
        pass
    _inp_cache.clear()
    _inp_cache[key] = periods
    return periods


def _stl_triangles(path):
    """Triangle count of a binary STL from its header (None if it isn't one)."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(80)
            n = int.from_bytes(f.read(4), "little")
        return n if size == 84 + 50 * n else None
    except Exception:
        return None


def read_fea_progress(results_directory, since=None):
    """
    Stage and fraction complete of the FEA run in a results folder.
    `since` = when the current optimization iteration started (files older
    than that belong to the previous iteration and are ignored).

    Stages, in the order PrePoMax/CalculiX write files to the work folder:
      geometry.stl  - PrePoMax hands one part at a time to NetGen
      geometry.vol  - NetGen finished meshing that part
      <model>.inp   - mesh done, model exported, CalculiX starting
      <model>.sta   - CalculiX status, updated after every increment
    """
    out = {"stage": "No FEA files yet", "fraction": 0.0, "detail": ""}
    if not results_directory or not os.path.isdir(results_directory):
        return out
    now = time.time()

    def newest(pattern):
        files = glob.glob(os.path.join(results_directory, pattern))
        return max(files, key=os.path.getmtime) if files else None

    def fresh(path):
        return path is not None and (since is None or os.path.getmtime(path) >= since - 2)

    inp, sta = newest("*.inp"), newest("*.sta")
    geo_stl = os.path.join(results_directory, "geometry.stl")
    geo_vol = os.path.join(results_directory, "geometry.vol")
    geo_stl = geo_stl if os.path.isfile(geo_stl) else None
    geo_vol = geo_vol if os.path.isfile(geo_vol) else None
    mt = lambda p: os.path.getmtime(p)

    # CalculiX solving (status file newer than the exported model)
    if fresh(sta) and (not inp or mt(sta) >= mt(inp) - 1):
        return _sta_progress(sta, inp, out)

    # Model exported, CalculiX starting up
    if fresh(inp):
        out.update(stage="CalculiX: starting", fraction=0.0,
                   detail=f"mesh finished and model exported {now - mt(inp):.0f} s ago")
        return out

    # PrePoMax meshing, one part at a time
    if fresh(geo_stl) or fresh(geo_vol):
        meshing_now = fresh(geo_stl) and (not fresh(geo_vol) or mt(geo_stl) > mt(geo_vol))
        if meshing_now:
            n = _stl_triangles(geo_stl)
            size_mb = os.path.getsize(geo_stl) / 1e6
            is_specimen = (n > 1000) if n is not None else size_mb > 0.3
            part = "the specimen (the slow part of meshing)" if is_specimen else "a support/anvil cylinder"
            out.update(stage=f"PrePoMax: meshing {part}",
                       detail=(f"started {now - mt(geo_stl):.0f} s ago" +
                               (f", {n:,} surface triangles" if n else "") +
                               "\nThe specimen is meshed last; the model is exported when it finishes."))
        else:
            out.update(stage="PrePoMax: part meshed, moving on",
                       detail=f"last part finished {now - mt(geo_vol):.0f} s ago")
        return out

    # Iteration started, nothing written yet
    if since is not None:
        out.update(stage="PrePoMax: starting, importing geometry",
                   detail=f"iteration started {(now - since) / 60:.1f} min ago")
    return out


def _sta_progress(sta, inp, out):
    """Progress from CalculiX's .sta file and the step periods in the .inp."""
    periods = step_periods_from_inp(inp) if inp else []
    total = sum(periods) if periods else None
    last = None
    try:
        with open(sta, errors="replace") as f:
            for line in f:
                vals = line.split()
                if len(vals) == 7 and all(_num(v) is not None for v in vals):
                    last = [_num(v) for v in vals]
    except Exception:
        pass
    age = time.time() - os.path.getmtime(sta)
    if last is None:
        out.update(stage="CalculiX: starting", detail=f"status file updated {age:.0f} s ago")
        return out
    step, inc, att, itrs, tot_time, step_time, inc_time = last
    frac = min(tot_time / total, 1.0) if total else 0.0
    out.update(stage="CalculiX: solving" if frac < 0.999 else "CalculiX: finished",
               fraction=frac,
               detail=(f"step {int(step)}" + (f" of {len(periods)}" if periods else "") +
                       f", increment {int(inc)}, total time {tot_time:.3g}" +
                       (f" / {total:.3g}" if total else "") +
                       f"\nlast increment: {int(itrs)} iterations, {int(att)} attempt(s); "
                       f"status file updated {age:.0f} s ago"))
    return out


def scan_jobs(jobs_root):
    jobs = []
    try:
        folders = sorted(d for d in os.listdir(jobs_root) if os.path.isdir(os.path.join(jobs_root, d)))
    except Exception:
        return jobs
    for name in folders:
        folder = os.path.join(jobs_root, name)
        cfg = read_job_yaml(folder)
        if cfg is None:
            continue
        job_name = cfg.get("job_name", name)
        files = os.listdir(folder)
        errors = [f for f in files if "_ERROR_" in f]
        if f"{job_name}.result" in files:
            status = "done"
        elif ".lock" in files:
            status = "running"
        elif errors:
            status = "failed"
        else:
            status = "pending"
        results_dir = cfg.get("results_directory")
        hist = read_history(results_dir) if status in ("running", "done") else []
        jobs.append(dict(name=job_name, status=status, attempts=len(errors), cfg=cfg,
                         results_dir=results_dir, history=hist))
    return jobs


def pick_current_job(jobs):
    """The running job whose files on this computer changed most recently
    (falls back to the most recently finished one so its results stay visible)."""
    def last_activity(job):
        rd = job["results_dir"]
        if not rd or not os.path.isdir(rd):
            return -1
        paths = glob.glob(os.path.join(rd, "*.sta")) + glob.glob(os.path.join(rd, "*.inp")) + \
                glob.glob(os.path.join(rd, HISTORY_FILENAME))
        return max((os.path.getmtime(p) for p in paths), default=-1)
    for wanted in ("running", "done"):
        cands = [(last_activity(j), j) for j in jobs if j["status"] == wanted]
        cands = [c for c in cands if c[0] > 0]
        if cands:
            return max(cands, key=lambda c: c[0])[1]
    return None


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw(fig, axes, jobs_root):
    ax_stiff, ax_mod, ax_fea, ax_jobs = axes
    for ax in axes:
        ax.clear()
    jobs = scan_jobs(jobs_root)
    cur = pick_current_job(jobs)
    now = time.strftime("%H:%M:%S")
    fig.suptitle(f"FEA optimization progress  ·  updated {now}  ·  refreshes every {REFRESH_SECONDS} s",
                 fontsize=11, color=TEXT2, x=0.01, ha="left")

    # --- stiffness and modulus per iteration --------------------------------
    hist = cur["history"] if cur else []
    title = cur["name"] if cur else "No running job with results on this computer"
    done = [r for r in hist if r["status"] == "done" and _num(r["fea_stiffness"]) is not None]
    target = _num(cur["cfg"].get("target_stiffness")) if cur else None
    for ax in (ax_stiff, ax_mod):
        style_axis(ax)
    if done:
        it = [int(r["iteration"]) for r in done]
        k = [_num(r["fea_stiffness"]) for r in done]
        e = [_num(r["modulus"]) for r in done]
        ax_stiff.plot(it, k, color=SERIES, linewidth=2, marker="o", markersize=8,
                      markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax_mod.plot(it, e, color=SERIES, linewidth=2, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax_stiff.annotate(f"{k[-1]:.1f} N/mm", (it[-1], k[-1]), xytext=(8, 0),
                          textcoords="offset points", va="center", fontsize=9, color=TEXT)
        ax_mod.annotate(f"{e[-1]:.0f} MPa", (it[-1], e[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TEXT)
    if target is not None:
        ax_stiff.axhline(target, color=TEXT2, linestyle="--", linewidth=1.2, zorder=2)
        ax_stiff.annotate(f"target {target:.1f} N/mm", (0.01, target), xycoords=("axes fraction", "data"),
                          xytext=(0, 4), textcoords="offset points", fontsize=9, color=TEXT2)
    running = [r for r in hist if r["status"] == "running"]
    iteration_note = ""
    if running and cur and cur["status"] == "running":
        r = running[-1]
        mins = (time.time() - _num(r["timestamp"])) / 60
        times = [_num(x["seconds"]) for x in done if _num(x["seconds"])]
        typical = f" (earlier iterations averaged {sum(times)/len(times)/60:.0f} min)" if times else ""
        iteration_note = (f"Iteration {r['iteration']}: modulus {float(r['modulus']):.0f} MPa\n"
                          f"running for {mins:.0f} min{typical}")
    ax_stiff.set_title(f"{title}\nFEA stiffness per iteration", loc="left", fontsize=10, color=TEXT)
    ax_stiff.set_ylabel("Stiffness (N/mm)", color=TEXT2, fontsize=9)
    ax_mod.set_title("Modulus tried", loc="left", fontsize=10, color=TEXT)
    ax_mod.set_ylabel("Modulus (MPa)", color=TEXT2, fontsize=9)
    ax_mod.set_xlabel("Iteration", color=TEXT2, fontsize=9)
    if not done:
        ax_stiff.text(0.5, 0.5, "No completed iterations yet", transform=ax_stiff.transAxes,
                      ha="center", va="center", color=TEXT2)
    for ax in (ax_stiff, ax_mod):
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.margins(x=0.12)

    # --- current FEA run ----------------------------------------------------
    ax_fea.set_axis_off()
    ax_fea.set_title("Current FEA run", loc="left", fontsize=10, color=TEXT)
    since = _num(running[-1]["timestamp"]) if running else None
    fea = read_fea_progress(cur["results_dir"], since) if cur and cur["status"] == "running" else \
        {"stage": "Idle", "fraction": 0.0, "detail": ""}
    ax_fea.set_xlim(0, 1)
    ax_fea.set_ylim(0, 1)
    ax_fea.add_patch(matplotlib.patches.FancyBboxPatch((0.0, 0.50), 1.0, 0.10, boxstyle="round,pad=0,rounding_size=0.02",
                                                       facecolor=GRID, edgecolor="none"))
    if fea["fraction"] > 0:
        ax_fea.add_patch(matplotlib.patches.FancyBboxPatch((0.0, 0.50), max(fea["fraction"], 0.02), 0.10,
                                                           boxstyle="round,pad=0,rounding_size=0.02",
                                                           facecolor=SERIES, edgecolor="none"))
    ax_fea.text(0.0, 0.67, f"{fea['stage']}", fontsize=10, color=TEXT, va="center")
    ax_fea.text(1.0, 0.67, f"{fea['fraction']*100:.0f}%", fontsize=10, color=TEXT, va="center", ha="right")
    ax_fea.text(0.0, 0.40, fea["detail"], fontsize=9, color=TEXT2, va="top", linespacing=1.5)
    if iteration_note:
        ax_fea.text(0.0, 0.98, iteration_note, fontsize=9, color=TEXT, va="top", linespacing=1.5)

    # --- job list -------------------------------------------------------------
    ax_jobs.set_axis_off()
    counts = {s: sum(j["status"] == s for j in jobs) for s in STATUS_STYLE}
    summary = "   ".join(f"{STATUS_STYLE[s][1].title()}: {counts[s]}" for s in ("done", "running", "failed", "pending"))
    ax_jobs.set_title(f"Jobs ({len(jobs)})    {summary}", loc="left", fontsize=10, color=TEXT)
    max_rows = 14
    for i, j in enumerate(jobs[:max_rows]):
        y = 0.95 - i * (0.95 / max_rows)
        color, label = STATUS_STYLE[j["status"]]
        ax_jobs.plot([0.01], [y], marker="o", markersize=8, color=color, transform=ax_jobs.transAxes, clip_on=False)
        extra = []
        n_done = sum(r["status"] == "done" for r in j["history"])
        if n_done:
            extra.append(f"{n_done} iteration{'s' if n_done != 1 else ''}")
        if j["attempts"]:
            extra.append(f"{j['attempts']} failed attempt{'s' if j['attempts'] != 1 else ''}")
        ax_jobs.text(0.04, y, f"{label:<8}", transform=ax_jobs.transAxes, va="center", fontsize=9,
                     color=TEXT, family="monospace", fontweight="bold")
        ax_jobs.text(0.20, y, j["name"] + ("   ·   " + ", ".join(extra) if extra else ""),
                     transform=ax_jobs.transAxes, va="center", fontsize=9, color=TEXT)
    if len(jobs) > max_rows:
        ax_jobs.text(0.04, 0.0, f"+ {len(jobs) - max_rows} more", transform=ax_jobs.transAxes,
                     fontsize=9, color=TEXT2)
    if not jobs:
        ax_jobs.text(0.04, 0.9, f"No job folders found in\n{jobs_root}", transform=ax_jobs.transAxes,
                     fontsize=9, color=TEXT2, va="top")


def build_figure(plt):
    fig = plt.figure(figsize=(13, 7.5))
    try:
        fig.canvas.manager.set_window_title("FEA job monitor")
    except Exception:
        pass
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.45, wspace=0.18,
                          left=0.07, right=0.97, top=0.88, bottom=0.08)
    axes = (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]),
            fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]))
    return fig, axes


def load_jobs_root(config_path):
    for path in (config_path, os.path.join(os.path.dirname(os.path.abspath(__file__)), SETUP_CONFIG)):
        if os.path.isfile(path):
            with open(path) as f:
                return yaml.safe_load(f)["jobs_folder"]
    raise FileNotFoundError(f"Could not find {SETUP_CONFIG}")


def main():
    global REFRESH_SECONDS
    parser = argparse.ArgumentParser(description="Live progress window for run_jobs.py")
    parser.add_argument("--jobs-root", help="Jobs folder (default: jobs_folder in project_config.yaml)")
    parser.add_argument("--config", default=SETUP_CONFIG)
    parser.add_argument("--snapshot", help="Save one image to this path instead of opening a window")
    parser.add_argument("--refresh", type=float, default=REFRESH_SECONDS,
                        help=f"Seconds between updates (default {REFRESH_SECONDS})")
    args = parser.parse_args()
    REFRESH_SECONDS = max(1.0, args.refresh)
    jobs_root = args.jobs_root or load_jobs_root(args.config)

    if args.snapshot:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, axes = build_figure(plt)
    if args.snapshot:
        draw(fig, axes, jobs_root)
        fig.savefig(args.snapshot, dpi=100)
        return

    def update(_frame):
        try:
            draw(fig, axes, jobs_root)
        except Exception as e:   # never let a bad read close the window
            fig.suptitle(f"Monitor read error (will retry): {e}", fontsize=10, color="#dc3c3d", x=0.01, ha="left")

    anim = FuncAnimation(fig, update, interval=int(REFRESH_SECONDS * 1000), cache_frame_data=False)
    update(0)
    plt.show()
    del anim


if __name__ == "__main__":
    main()
