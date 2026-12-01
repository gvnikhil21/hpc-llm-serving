#!/usr/bin/env python3
"""Plot concurrency sweeps from run CSVs under results/ into chart folders.

Runs labelled <config>-r1, -r2, -r3 are repeats of one configuration: charts show
the mean with a min-max band, and summary.csv gives mean/std/min/max across repeats.
Headline capacity metric: the largest concurrency level where at least 95% of
requests meet the SLO.
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

METRICS = [
    ("throughput_tok_s", "Aggregate throughput (output tok/s)", "throughput.png"),
    ("ttft_p95_s", "p95 TTFT (s)", "ttft_p95.png"),
    ("itl_p95_ms", "p95 inter-token latency (ms)", "itl_p95.png"),
    ("goodput_rps", "Goodput (req/s meeting SLO)", "goodput.png"),
    ("kv_cache_peak_pct", "Peak KV-cache usage (%)", "kv_cache_peak.png"),
    ("requests_waiting_peak", "Peak requests waiting in queue", "queue_waiting_peak.png"),
    ("prefix_hit_rate_pct", "Prefix-cache hit rate (%)", "prefix_hit_rate.png"),
]
SLO_ATTAINMENT_TARGET = 95.0
# Labels ending in -r1, -r2, ... are repeats of the same configuration.
REPEAT_SUFFIX = r"-r\d+$"
REPEAT_SUFFIX_CAPTURE = r"-r(\d+)$"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results", help="Folder searched recursively for run CSVs.")
    parser.add_argument("--out", default="results", help="Base folder; each combined run creates a subfolder here.")
    parser.add_argument("--out-dir", help="Write charts to this folder instead of creating a new one.")
    parser.add_argument("--labels", nargs="+", help="Only plot these labels (default: all).")
    args = parser.parse_args()

    # Skip chart folders' summary.csv; only run CSVs carry data.
    files = sorted(f for f in Path(args.results).rglob("*.csv") if f.parent.name != "plots")
    if not files:
        raise SystemExit(f"No CSV files found in {args.results}/")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    # "awq-int4-r1" and "awq-int4-r2" are repeats of the config "awq-int4".
    df["config"] = df["label"].str.replace(REPEAT_SUFFIX, "", regex=True)
    df["repeat"] = df["label"].str.extract(REPEAT_SUFFIX_CAPTURE, expand=False).fillna("1")

    if args.labels:
        known = set(df["label"]) | set(df["config"])
        missing = sorted(set(args.labels) - known)
        if missing:
            raise SystemExit(f"Labels not found in results: {', '.join(missing)}")
        df = df[df["label"].isin(args.labels) | df["config"].isin(args.labels)]
        labels_used = args.labels
    else:
        labels_used = sorted(df["config"].unique())

    if args.out_dir:
        out = Path(args.out_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = Path(args.out) / f"{stamp}_{'_'.join(labels_used)}"
    charts = out / "plots" if not args.out_dir else out
    charts.mkdir(parents=True, exist_ok=True)

    concurrencies = sorted(df["concurrency"].unique())
    for column, title, filename in METRICS:
        # CSVs from before server metrics were recorded lack these columns.
        if column not in df.columns or df[column].isna().all():
            continue
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for config, group in df.groupby("config"):
            # Mean across repeats, with a min-max band when there is more than one repeat.
            stats = group.groupby("concurrency")[column].agg(["mean", "min", "max"]).reset_index()
            (line,) = ax.plot(stats["concurrency"], stats["mean"], marker="o", label=config)
            if group["repeat"].nunique() > 1:
                ax.fill_between(
                    stats["concurrency"], stats["min"], stats["max"], color=line.get_color(), alpha=0.15
                )
        ax.set_xscale("log", base=2)
        ax.set_xticks(concurrencies)
        ax.set_xticklabels([str(c) for c in concurrencies])
        ax.set_xlabel("Concurrent users")
        ax.set_ylabel(title)
        ax.set_title(f"{title} vs concurrency")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(charts / filename, dpi=150)
        plt.close(fig)

    # Per run: max users within SLO. Per config: mean/std/min/max across repeats.
    per_run = []
    for (config, repeat), group in df.groupby(["config", "repeat"]):
        ok = group[group["slo_attainment_pct"] >= SLO_ATTAINMENT_TARGET]
        per_run.append(
            {
                "config": config,
                "repeat": repeat,
                "peak_throughput_tok_s": group["throughput_tok_s"].max(),
                "max_users_within_slo": int(ok["concurrency"].max()) if len(ok) else 0,
            }
        )
    runs_df = pd.DataFrame(per_run)
    summary_df = (
        runs_df.groupby("config")
        .agg(
            repeats=("repeat", "count"),
            peak_throughput_mean=("peak_throughput_tok_s", "mean"),
            peak_throughput_std=("peak_throughput_tok_s", "std"),
            max_users_mean=("max_users_within_slo", "mean"),
            max_users_min=("max_users_within_slo", "min"),
            max_users_max=("max_users_within_slo", "max"),
        )
        .reset_index()
        .round(2)
    )
    runs_df.to_csv(charts / "runs_summary.csv", index=False)
    summary_df.to_csv(charts / "summary.csv", index=False)
    print(summary_df.to_string(index=False))
    print(f"Wrote run to {out}/")


if __name__ == "__main__":
    main()
