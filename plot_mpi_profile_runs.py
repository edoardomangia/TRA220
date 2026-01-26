#!/usr/bin/env python3
import argparse
import csv
import os
import re
from collections import defaultdict


RUN_RE = re.compile(
    r"RUN\s+ni=(\d+)\s+nj=(\d+)\s+nk=(\d+)\s+niter=(\d+)\s+type=([A-Za-z0-9_]+)\s+ranks=(\d+)"
)

SUMMARY_START = "MPI profile summary (bytes):"
SUMMARY_END = "MPI profile ops (bytes):"


def parse_runs(lines):
    runs = []
    for line in lines:
        m = RUN_RE.search(line)
        if not m:
            continue
        runs.append(
            {
                "ni": int(m.group(1)),
                "nj": int(m.group(2)),
                "nk": int(m.group(3)),
                "niter": int(m.group(4)),
                "dtype": m.group(5),
                "ranks": int(m.group(6)),
            }
        )
    return runs


def parse_mpi_summary(lines):
    in_summary = False
    entries = []
    current = None

    for line in lines:
        if SUMMARY_START in line:
            in_summary = True
            continue
        if SUMMARY_END in line:
            break
        if not in_summary:
            continue

        stripped = line.strip()
        if not stripped:
            continue

        if stripped.endswith(".csv") and "mpi_profile_" in stripped:
            if current:
                entries.append(current)
            current = {"file": stripped}
            continue

        if current is None:
            continue

        if stripped.startswith("host "):
            current["host"] = stripped.split("host ", 1)[1].strip()
        elif stripped.startswith("rank "):
            current["rank"] = stripped.split("rank ", 1)[1].strip()
        elif stripped.startswith("total ="):
            current["total_bytes"] = int(stripped.split("=")[1].strip())
        elif stripped.startswith("send  ="):
            current["send_bytes"] = int(stripped.split("=")[1].strip())
        elif stripped.startswith("recv  ="):
            current["recv_bytes"] = int(stripped.split("=")[1].strip())
        elif stripped.startswith("msgs  ="):
            current["msgs"] = int(stripped.split("=")[1].strip())

    if current:
        entries.append(current)

    # Keep only complete entries
    required = {"file", "host", "rank", "total_bytes", "send_bytes", "recv_bytes", "msgs"}
    return [e for e in entries if required.issubset(e)]


def aggregate_by_run(runs, entries):
    # Group entries by host+rank, preserve order
    by_key = defaultdict(list)
    for e in entries:
        key = (e["host"], e["rank"])
        by_key[key].append(e)

    # Ensure each rank has entries for all runs
    run_count = len(runs)
    for key, vals in by_key.items():
        if len(vals) != run_count:
            raise RuntimeError(
                f"Mismatch for {key}: {len(vals)} entries vs {run_count} runs"
            )

    # Aggregate across ranks per run index
    rows = []
    keys = sorted(by_key.keys())
    for idx, run in enumerate(runs):
        total = sum(by_key[k][idx]["total_bytes"] for k in keys)
        send = sum(by_key[k][idx]["send_bytes"] for k in keys)
        recv = sum(by_key[k][idx]["recv_bytes"] for k in keys)
        msgs = sum(by_key[k][idx]["msgs"] for k in keys)
        row = {
            "run_index": idx,
            **run,
            "total_bytes": total,
            "send_bytes": send,
            "recv_bytes": recv,
            "msgs": msgs,
        }
        rows.append(row)
    return rows


def write_csv(rows, out_csv):
    fields = [
        "run_index",
        "ni",
        "nj",
        "nk",
        "niter",
        "dtype",
        "ranks",
        "total_bytes",
        "send_bytes",
        "recv_bytes",
        "msgs",
    ]
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def plot_rows(rows, title_prefix, out_dir):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"matplotlib not available ({exc}); skipping plots")
        return

    # group by grid size then dtype
    by_grid = defaultdict(list)
    for r in rows:
        grid = (r["ni"], r["nj"], r["nk"])
        by_grid[grid].append(r)

    markers = {
        "half": "o",
        "float": "s",
        "double": "^",
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    axes = axes.ravel()
    metrics = [
        ("total_bytes", "total bytes (GiB)", 1.0 / (1024 ** 3)),
        ("send_bytes", "send bytes (GiB)", 1.0 / (1024 ** 3)),
        ("recv_bytes", "recv bytes (GiB)", 1.0 / (1024 ** 3)),
        ("msgs", "messages", 1.0),
    ]

    for ax, (key, label, scale) in zip(axes, metrics):
        for grid, points in sorted(by_grid.items()):
            # split by dtype within each grid size
            by_dtype = defaultdict(list)
            for p in points:
                by_dtype[p["dtype"]].append(p)
            for dtype, dpoints in sorted(by_dtype.items()):
                dpoints = sorted(dpoints, key=lambda x: x["niter"])
                xs = [p["niter"] for p in dpoints]
                ys = [p[key] * scale for p in dpoints]
                gname = f"{grid[0]}^3" if grid[0] == grid[1] == grid[2] else f"{grid[0]}x{grid[1]}x{grid[2]}"
                label_txt = f"{gname} {dtype}"
                ax.plot(
                    xs,
                    ys,
                    marker=markers.get(dtype, "o"),
                    linewidth=1.6,
                    label=label_txt,
                )
        ax.set_ylabel(label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3, which="both")

    axes[-2].set_xlabel("niter")
    axes[-1].set_xlabel("niter")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", fontsize=8)

    fig.suptitle(f"{title_prefix}")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = os.path.join(out_dir, f"mpi_profile_runs_{title_prefix}.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


def process_file(path, out_dir):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    runs = parse_runs(lines)
    if not runs:
        raise RuntimeError(f"No RUN entries found in {path}")

    entries = parse_mpi_summary(lines)
    if not entries:
        raise RuntimeError(f"No MPI profile summary found in {path}")

    rows = aggregate_by_run(runs, entries)

    base = os.path.splitext(os.path.basename(path))[0]
    out_csv = os.path.join(out_dir, f"mpi_profile_runs_{base}.csv")
    write_csv(rows, out_csv)

    plot_rows(rows, base, out_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Plot MPI profile totals vs run parameters from .out logs"
    )
    parser.add_argument("out_files", nargs="+", help=".out files to parse")
    parser.add_argument("--out-dir", default="output", help="output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for path in args.out_files:
        process_file(path, args.out_dir)


if __name__ == "__main__":
    main()
