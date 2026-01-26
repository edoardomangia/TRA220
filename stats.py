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


def extract_mpi_host(path):
    base = os.path.basename(path)
    match = re.search(r"mpi_profile_([^_]+)_rank", base)
    if match:
        return match.group(1)
    return None


def extract_gpu_host(path):
    base = os.path.basename(path)
    if "_" not in base:
        return None
    match = re.match(r".+_([^.]+)\.csv$", base)
    if match:
        return match.group(1)
    return None


def parse_solver_log(path):
    total_ms = 0.0
    if not path or not os.path.isfile(path):
        return 0.0
    pattern = re.compile(r"GPU Poisson solve(?: \(MPI\))?:\s*([0-9.]+)\s*ms")
    with open(path) as fh:
        for line in fh:
            match = pattern.search(line)
            if match:
                try:
                    total_ms += float(match.group(1))
                except ValueError:
                    continue
    return total_ms / 1000.0


def parse_solver_runs(path):
    runs = []
    if not path or not os.path.isfile(path):
        return runs
    run_pattern = re.compile(
        r"RUN\s+ni=(\d+)\s+nj=(\d+)\s+nk=(\d+)\s+niter=(\d+)\s+type=([A-Za-z0-9_]+)\s+ranks=(\d+)"
    )
    ms_pattern = re.compile(r"GPU Poisson solve(?: \(MPI\))?:\s*([0-9.]+)\s*ms")
    pending = None
    with open(path) as fh:
        for line in fh:
            match = run_pattern.search(line)
            if match:
                pending = {
                    "ni": int(match.group(1)),
                    "nj": int(match.group(2)),
                    "nk": int(match.group(3)),
                    "niter": int(match.group(4)),
                    "type": match.group(5),
                    "ranks": int(match.group(6)),
                }
                continue
            if pending:
                match = ms_pattern.search(line)
                if match:
                    try:
                        pending["ms"] = float(match.group(1))
                        runs.append(pending)
                    except ValueError:
                        pass
                    pending = None
    return runs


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
    host = extract_mpi_host(path) or "unknown"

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

        op_key = (host, rank, op, direction)
        op_entry = op_summaries.setdefault(
            op_key, {"bytes": 0, "msgs": 0, "file": path, "host": host}
        )
        op_entry["bytes"] += bytes_val
        op_entry["msgs"] += 1

    for rank, data in sorted(per_rank.items(), key=lambda x: int(x[0])):
        row = {"file": path, "rank": rank, "host": host}
        row.update(data)
        summaries.append(row)


def write_mpi_summaries(out_dir, summaries, op_summaries):
    summary_path = os.path.join(out_dir, "mpi_profile_summary.csv")
    fields = [
        "file",
        "host",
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
        writer.writerow(["file", "host", "rank", "op", "dir", "bytes", "msgs"])
        for (host, rank, op, direction), data in sorted(
            op_summaries.items(),
            key=lambda x: (x[0][0], int(x[0][1]), x[0][2], x[0][3]),
        ):
            writer.writerow(
                [data["file"], host, rank, op, direction, data["bytes"], data["msgs"]]
            )
    print(f"wrote {ops_path}")

    print()
    print("MPI profile summary (bytes):")
    for row in summaries:
        file_label = os.path.basename(row["file"])
        print(f"  {file_label}")
        print(f"  host {row['host']}")
        print(f"  rank {row['rank']}")
        print(f"    total = {row['total_bytes']}")
        print(f"    send  = {row['send_bytes']}")
        print(f"    recv  = {row['recv_bytes']}")
        print(f"    msgs  = {row['msgs']}")

    print()
    print("MPI profile ops (bytes):")
    last_group = None
    for (host, rank, op, direction), data in sorted(
        op_summaries.items(),
        key=lambda x: (x[0][0], int(x[0][1]), x[0][2], x[0][3]),
    ):
        file_label = os.path.basename(data["file"])
        group = (file_label, host, rank, op)
        if last_group is not None and group != last_group:
            print()
        last_group = group
        print(f"  {file_label}")
        print(f"  host {host}")
        print(f"  rank {rank}")
        print(f"  {op} {direction}")
        print(f"    bytes = {data['bytes']}")
        print(f"    msgs  = {data['msgs']}")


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
        if idx not in per_gpu:
            per_gpu[idx] = {"time": []}
            for m, _ in metric_cols:
                per_gpu[idx][m] = []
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


def plot_solver_runtimes(path, out_dir):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"matplotlib not available ({exc}); skipping runtime plot for {path}")
        return

    runs = parse_solver_runs(path)
    if not runs:
        print(f"no runtime runs found in {path}")
        return

    series = {}
    for run in runs:
        key = (run["ni"], run["nj"], run["nk"], run["type"])
        series.setdefault(key, []).append((run["niter"], run["ms"]))

    fig, ax = plt.subplots(figsize=(9, 5))
    for (ni, nj, nk, dtype), points in sorted(series.items()):
        points = sorted(points, key=lambda x: x[0])
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        label = f"{ni}x{nj}x{nk} {dtype}"
        ax.plot(xs, ys, marker="o", linewidth=1.8, label=label)

    ax.set_xlabel("niter")
    ax.set_ylabel("runtime (ms)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()

    base = os.path.splitext(os.path.basename(path))[0]
    out_path = os.path.join(out_dir, f"{base}_runtimes.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot nvidia-smi CSV logs")
    parser.add_argument("paths", nargs="+", help="CSV log files")
    parser.add_argument("--out-dir", default="output", help="output directory")
    parser.add_argument("--solver-log", help="solver timing log path")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mpi_summaries = []
    mpi_op_summaries = {}
    power_by_host = {}
    mpi_hosts = set()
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
                host = extract_mpi_host(path)
                if host:
                    mpi_hosts.add(host)
                continue
            summarize(path, header, rows)
            idx_col = find_col(header, "index")
            power_col = find_col(header, "power.draw")
            if idx_col and power_col:
                idx_i = header.index(idx_col)
                power_i = header.index(power_col)
                host = extract_gpu_host(path) or "__default__"
                per_gpu = power_by_host.setdefault(host, {})
                for row in rows:
                    idx = row[idx_i].strip()
                    val = parse_float(row[power_i])
                    if val is None:
                        continue
                    data = per_gpu.setdefault(idx, {"sum": 0.0, "count": 0})
                    data["sum"] += val
                    data["count"] += 1
        plot_file(path, args.out_dir)

    if mpi_summaries:
        write_mpi_summaries(args.out_dir, mpi_summaries, mpi_op_summaries)

    solver_seconds = parse_solver_log(args.solver_log)
    if args.solver_log:
        plot_solver_runtimes(args.solver_log, args.out_dir)
    total_power = 0.0
    if mpi_summaries and solver_seconds > 0.0:
        print()
        print(f"MPI bytes/solver-time (solver_seconds={solver_seconds:.6f}):")

        if "__default__" in power_by_host and len(mpi_hosts) == 1:
            host = next(iter(mpi_hosts))
            power_by_host[host] = power_by_host.pop("__default__")
        elif "__default__" in power_by_host and len(mpi_hosts) != 1:
            power_by_host.pop("__default__")

        per_rank = {}
        for row in mpi_summaries:
            key = (row["host"], row["rank"])
            data = per_rank.setdefault(
                key, {"bytes": 0, "send": 0, "recv": 0, "msgs": 0}
            )
            data["bytes"] += int(row["total_bytes"])
            data["send"] += int(row["send_bytes"])
            data["recv"] += int(row["recv_bytes"])
            data["msgs"] += int(row["msgs"])

        total_bytes = 0
        total_power = 0.0
        for host, gpu_data in power_by_host.items():
            for idx, stats in gpu_data.items():
                if stats["count"] > 0:
                    total_power += stats["sum"] / stats["count"]

        for (host, rank), data in sorted(
            per_rank.items(), key=lambda x: (x[0][0], int(x[0][1]))
        ):
            total_bytes += data["bytes"]
            bytes_per_sec = data["bytes"] / solver_seconds
            power_w = None
            if host in power_by_host:
                if len(mpi_hosts) > 1:
                    gpu_idx = "0"
                else:
                    gpu_idx = str(rank)
                gpu_stats = power_by_host[host].get(gpu_idx)
                if gpu_stats and gpu_stats["count"] > 0:
                    power_w = gpu_stats["sum"] / gpu_stats["count"]
            if power_w:
                bytes_per_w = data["bytes"] / (solver_seconds * power_w)
                print(f"host {host}, rank {rank}: ")
                print(f"  bytes        = {data['bytes']}")
                print(f"  bytes_per_s  = {bytes_per_sec:.3f}")
                print(f"  bytes_per_w  = {bytes_per_w:.6f}")
                print(f"  power_w      = {power_w:.3f})")
            else:
                print(f"host {host}, rank {rank}: ")
                print(f"  bytes        = {data['bytes']}")
                print(f"  bytes_per_s  = {bytes_per_sec:.3f}")
                print(f"  bytes_per_w  = N/A")
                print(f"  power_w      = N/A)")

    if total_power > 0.0:
        total_bytes_per_w = total_bytes / (solver_seconds * total_power)
        total_bytes_per_s = total_bytes / solver_seconds
        print()
        print(f"(aggregate)")
        print(f"  bytes       = {total_bytes}")
        print(f"  bytes_per_s = {total_bytes_per_s:.3f}")
        print(f"  bytes_per_w = {total_bytes_per_w:.6f}")
        print(f"  power_w     = {total_power:.3f}")


if __name__ == "__main__":
    main()
