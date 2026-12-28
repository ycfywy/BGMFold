"""Read P2 logs without touching training. Show terminal trends and export a PNG snapshot."""
import argparse
import json
import math
import re
import shutil
from pathlib import Path

NEW = "bprna_new_tr1"
STYLES = {
    "full": ("Full", "#102e52", "o"),
    "concat_mlp": ("Concat + MLP", "#d55916", "s"),
    "concat_mlp_no_conv": ("Concat w/o conv", "#ac4f88", "D"),
    "1d_only": ("1D only", "#5877cf", "^"),
    "2d_only": ("2D only", "#079586", "v"),
    "attn_to_seq": ("Attn to seq", "#95621a", "P"),
    "seq_to_attn": ("Seq to attn", "#8151c0", "X"),
}
LOSS = re.compile(r"\[Train\] epoch=(\d+) finished\. avg_loss=([\d.eE+-]+)")


def read_run(folder):
    history = folder / "evaluations.json"
    rows = json.loads(history.read_text()) if history.exists() else []
    metrics = {key: {r["epoch"]: r[key] for r in rows if math.isfinite(r[key])}
               for key in ("vl0_f1", "f1")}
    log = folder / "launcher.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    metrics["loss"] = {int(e): float(v) for e, v in LOSS.findall(text) if math.isfinite(float(v))}
    return metrics


def terminal(runs):
    print("Macro F1  |  1 block = 5 epochs  |  shared scale within TS0  |  latest completed evaluation")
    print(f"{'Run':21} {'Epoch':>5} {'VL0':>8} {'Test':>8} {'Change':>8}  Test trend")
    for names in (list(STYLES), [NEW]):
        values = [v for k in names for v in runs[k]["f1"].values()]
        low, high = min(values, default=0), max(values, default=0)
        if names == [NEW]:
            print("bpRNA-new  |  separate scale")
        for name in names:
            f = runs[name]["f1"]
            if not f:
                print(f"{name:21}   pending")
                continue
            end = max(f)
            bars = "".join("·" if e not in f else "▁▂▃▄▅▆▇█"[round(7 * (f[e] - low) / (high - low or 1))]
                           for e in range(5, end + 1, 5))
            delta = f"{f[end] - f[end-5]:+.4f}" if end-5 in f else "-"
            print(f"{name:21} {end:5} {runs[name]['vl0_f1'].get(end,float('nan')):8.4f}"
                  f" {f[end]:8.4f} {delta:>8}  {bars}")
    full, concat = runs["full"]["f1"], runs["concat_mlp"]["f1"]
    common = full.keys() & concat.keys()
    if common:
        e = max(common)
        print(f"TS0 at epoch {e}: Full - Concat+MLP = {full[e] - concat[e]:+.4f}")


def plot(runs, run, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.7))
    fig.subplots_adjust(left=.065, right=.97, bottom=.09, top=.79, hspace=.48, wspace=.17)
    fig.text(.065, .937, "BGMFold   /   P2 training curves", size=20, weight="bold", color="#102e52")
    fig.text(.97, .94, run, ha="right", size=10, color="#57677a")
    panels = [("A   Validation  ·  VL0", "vl0_f1"), ("B   Test  ·  TS0", "f1"),
              ("C   Training loss  ·  TR0", "loss"), ("D   TR1 training  ·  macro F1", None)]
    for ax, (title, key) in zip(axes.flat, panels):
        ax.set_title(title, loc="left", weight="bold", pad=11, color="#102e52")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean loss" if key == "loss" else "Macro F1")
        ax.spines[["top", "right"]].set_visible(False)
        for edge in ("bottom", "left"):
            ax.spines[edge].set_color("#ced7e0")
        ax.tick_params(colors="#57677a", length=0, pad=6)
        ax.grid(axis="y", color="#e1e7ee", lw=.8)
        lines = [(runs[name][key], *style) for name, style in STYLES.items()] if key else [
            (runs[NEW]["vl0_f1"], "VL0", "#102e52", "o"),
            (runs[NEW]["f1"], "bpRNA-new", "#d55916", "s")]
        end = max(5, max(max(points, default=0) for points, *_ in lines))
        for j, (points, label, color, marker) in enumerate(lines):
            stride = 1 if key == "loss" else 5
            x = list(range(stride, max(points, default=0) + 1, stride))
            ax.plot(x, [points.get(i, math.nan) for i in x], label=label, color=color,
                    marker=marker, ms=4.5, markevery=max(1, len(x)//10) if stride == 1 else 1,
                    lw=2.5 if j == 0 else 1.65, zorder=10-j)
        if not any(points for points, *_ in lines):
            ax.text(.5, .5, "Waiting for epoch 1" if key == "loss" else "Waiting for epoch 5",
                    transform=ax.transAxes, ha="center", color="#65758a")
            ax.set_yticks([])
        ax.set_xlim(0, end * 1.03)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True, steps=[1, 2, 5, 10]))
        if not key:
            ax.legend(frameon=False, loc="best")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper left", ncol=7,
               bbox_to_anchor=(.058, .907), frameon=False, columnspacing=1.6, fontsize=10)
    fig.text(.065, .02, "A–C   Seven TR0 runs     /     D   Separate TR1 run     /     F1 evaluated every 5 epochs using VL0-selected thresholds",
             color="#57677a", size=10)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, help="Launch directory containing training/")
    parser.add_argument("--out", type=Path, help="Output directory for the PNG")
    args = parser.parse_args()
    marker = Path("/tmp/bgmfold_p2/latest")
    if not args.dir and not marker.is_file():
        parser.error("No P2 launcher record. Pass --dir with the launch directory.")
    folder = args.dir or Path(marker.read_text().strip())
    if not (folder / "training").is_dir():
        parser.error(f"Training directory missing. Check {folder}/launcher.log")
    name = folder.parent.name
    runs = {k: read_run(folder / "training" / k / "logs") for k in (*STYLES, NEW)}
    terminal(runs)
    if not any(r["loss"] or r["f1"] for r in runs.values()):
        print("No completed epochs yet. Check --status or the launcher log.")
        return
    path = folder / "p2_trends.png"
    try:
        plot(runs, name, path)
    except ImportError as exc:
        print(f"PNG unavailable ({exc}). TensorBoard: /primus_oss/summary/{name}")
        return
    print(f"Local PNG: {path}")
    out = args.out or Path("/primus_oss/output") / name
    if args.out or Path("/primus_oss/output").is_dir():
        out.mkdir(parents=True, exist_ok=True)
        if out.resolve() != folder.resolve():
            shutil.copyfile(path, out / path.name)
            print(f"Exported: {out / path.name}")


if __name__ == "__main__":
    main()
