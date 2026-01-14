#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import os
import re
import sys


def parse_float(value):
    value = value.strip()
    if not value or value in {"N/A", "Not Supported"}:
        return None
    match = re.findall(r"[-+]?\d*\.?\d+", value)
    if not match:
        return None
    try:
        return float(match[0])
    except ValueError:
        return None


def parse_timestamp(value):
    value = value.strip()
    try:
        return dt.datetime.strptime(value, "%Y/%m/%d %H:%M:%S.%f")
    except ValueError:
        return None


def parse_int(value):
    value = value.strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def load_csv(path):
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            return None, None
        rows = []
        for row in reader:
            if len(row) != len(header):
                continue
            rows.append(row)
    return header, rows


def find_col(header, prefix):
    for name in header:
        if name.strip().startswith(prefix):
            return name
    return None


def is_mpi_profile_header(header):
    required = {"op", "dir", "bytes", "rank"}
    names = {h.strip() for h in header}
    return required.issubset(names)


def summarize(path, header, rows):
    idx_col = find_col(header, "index")
    power_col = find_col(header, "power.draw")
    temp_col = find_col(header, "temperature.gpu")
    clock_col = find_col(header, "clocks.sm")
    util_col = find_col(header, "utilization.gpu")

    if not idx_col:
        return

    idx_i = header.index(idx_col)
    cols = {
        "power.draw": power_col,
        "temperature.gpu": temp_col,
        "clocks.sm": clock_col,
        "utilization.gpu": util_col,
    }
    cols = {k: v for k, v in cols.items() if v}

    per_gpu = {}
    for row in rows:
        idx = row[idx_i].strip()
        per_gpu.setdefault(idx, {k: [] for k in cols})
        for key, col in cols.items():
            val = parse_float(row[header.index(col)])
            if val is not None:
                per_gpu[idx][key].append(val)

    print(f"Summary for {path}:")
    for idx, data in sorted(per_gpu.items()):
        print(f"  GPU {idx}:")
        for key, values in data.items():
            if values:
                avg = sum(values) / len(values)
                print(f"    avg {key} : {avg:.3f}")
    print()


def summarize_mpi_profile(path, header, rows, summaries, op_summaries):
    idx = {name: header.index(name) for name in header}
    rank_i = idx["rank"]
    op_i = idx["op"]
    dir_i = idx["dir"]
    bytes_i = idx["bytes"]

    per_rank = {}

    for row in rows:
        rank = row[rank_i].strip()
        op = row[op_i].strip()
        direction = row[dir_i].strip()
        bytes_val = parse_int(row[bytes_i])
        if bytes_val is None:
            continue

        data = per_rank.setdefault(
            rank,
            {
                "total_bytes": 0,
                "send_bytes": 0,
                "recv_bytes": 0,
                "collective_send_bytes": 0,
                "collective_recv_bytes": 0,
                "msgs": 0,
                "send_msgs": 0,
                "recv_msgs": 0,
                "collective_send_msgs": 0,
                "collective_recv_msgs": 0,
            },
        )

        data["total_bytes"] += bytes_val
        data["msgs"] += 1

        if direction == "send":
            data["send_bytes"] += bytes_val
            data["send_msgs"] += 1
        elif direction == "recv":
            data["recv_bytes"] += bytes_val
            data["recv_msgs"] += 1
        elif direction == "collective_send":
            data["collective_send_bytes"] += bytes_val
            data["collective_send_msgs"] += 1
        elif direction == "collective_recv":
            data["collective_recv_bytes"] += bytes_val
            data["collective_recv_msgs"] += 1

        op_key = (rank, op, direction)
        op_entry = op_summaries.setdefault(
            op_key, {"bytes": 0, "msgs": 0, "file": path}
        )
        op_entry["bytes"] += bytes_val
        op_entry["msgs"] += 1

    for rank, data in sorted(per_rank.items(), key=lambda x: int(x[0])):
        row = {"file": path, "rank": rank}
        row.update(data)
        summaries.append(row)


def write_mpi_summaries(out_dir, summaries, op_summaries):
    summary_path = os.path.join(out_dir, "mpi_profile_summary.csv")
    fields = [
        "file",
        "rank",
        "total_bytes",
        "send_bytes",
        "recv_bytes",
        "collective_send_bytes",
        "collective_recv_bytes",
        "msgs",
        "send_msgs",
        "recv_msgs",
        "collective_send_msgs",
        "collective_recv_msgs",
    ]
    with open(summary_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)
    print(f"wrote {summary_path}")

    ops_path = os.path.join(out_dir, "mpi_profile_ops.csv")
    with open(ops_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "rank", "op", "dir", "bytes", "msgs"])
        for (rank, op, direction), data in sorted(
            op_summaries.items(), key=lambda x: (int(x[0][0]), x[0][1], x[0][2])
        ):
            writer.writerow([data["file"], rank, op, direction, data["bytes"], data["msgs"]])
    print(f"wrote {ops_path}")


def plot_file(path, out_dir):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"matplotlib not available ({exc}); skipping plots for {path}")
        return

    header, rows = load_csv(path)
    if not header or not rows:
        print(f"no data in {path}")
        return

    idx_col = find_col(header, "index")
    ts_col = find_col(header, "timestamp")
    if not idx_col or not ts_col:
        print(f"missing index/timestamp in {path}")
        return

    idx_i = header.index(idx_col)
    ts_i = header.index(ts_col)

    metrics = [
        "power.draw",
        "temperature.gpu",
        "clocks.sm",
        "utilization.gpu",
        "memory.used",
    ]
    metric_cols = [find_col(header, m) for m in metrics]
    metric_cols = [(m, c) for m, c in zip(metrics, metric_cols) if c]
    if not metric_cols:
        print(f"no plot metrics found in {path}")
        return

    per_gpu = {}
    for row in rows:
        idx = row[idx_i].strip()
        per_gpu.setdefault(idx, {m: [] for m, _ in metric_cols})
        per_gpu.setdefault(idx, {"time": []})
        ts = parse_timestamp(row[ts_i])
        per_gpu[idx]["time"].append(ts)
        for m, col in metric_cols:
            val = parse_float(row[header.index(col)])
            per_gpu[idx][m].append(val)

    fig, axes = plt.subplots(len(metric_cols), 1, figsize=(10, 2.2 * len(metric_cols)), sharex=True)
    if len(metric_cols) == 1:
        axes = [axes]

    for ax, (m, _) in zip(axes, metric_cols):
        for idx, data in sorted(per_gpu.items()):
            ax.plot(data["time"], data[m], label=f"GPU {idx}")
        ax.set_ylabel(m)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("time")
    fig.tight_layout()

    base = os.path.splitext(os.path.basename(path))[0]
    out_path = os.path.join(out_dir, f"{base}_plots.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot nvidia-smi CSV logs")
    parser.add_argument("paths", nargs="+", help="CSV log files")
    parser.add_argument("--out-dir", default="output", help="output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mpi_summaries = []
    mpi_op_summaries = {}
    for path in args.paths:
        if not os.path.isfile(path):
            print(f"missing {path}")
            continue
        header, rows = load_csv(path)
        if header and rows:
            if is_mpi_profile_header(header):
                base = os.path.basename(path)
                if base.startswith("mpi_profile_") and "_rank" not in base:
                    print(f"skipping aggregated MPI profile file {path}")
                    continue
                summarize_mpi_profile(path, header, rows, mpi_summaries, mpi_op_summaries)
                continue
            summarize(path, header, rows)
        plot_file(path, args.out_dir)

    if mpi_summaries:
        write_mpi_summaries(args.out_dir, mpi_summaries, mpi_op_summaries)


if __name__ == "__main__":
    main()
