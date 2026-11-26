import json
import numpy as np
import matplotlib.pyplot as plt

GROUP_SIZE = 10
OBS_RADIUS = [0.5, 0.75, 1.0]
N_HORIZON = 10

METHODS = [
    {"path": "psf_quad_results_PSF_sim.jsonl", "label": "Performance-aware"},
    {"path": "psf_quad_results_SSF_sim.jsonl", "label": "Standard"},
]

# metric key in the jsonl -> axis label
METRICS = {
    "episode_reward":  "Episode Return",
    "min_clearance":   "Min. Clearance [m]",
    "slack_frequency": "Slack Frequency",
    "slack_max":       r"Max. Slack per Step [m$^2$]",
    "timings_max_ms":  "Max. Computation Time [ms]",
}

# divide summed slack by N to get the average per prediction step
SCALE = {
    "slack_max": 1.0 / N_HORIZON,
}

FONT_LEGEND = 12
FONT_AXIS_LABEL = 13
FONT_TICK = 11


def load_metric(path, key):
    with open(path) as f:
        results = [json.loads(line) for line in f]
    if not all(key in r for r in results):
        return None  # e.g. slack metrics absent with hard constraints
    return np.array([r[key] for r in results], dtype=float)


def grouped_stats(values, group_size):
    n_groups = int(np.ceil(len(values) / group_size))
    if len(values) % group_size:
        print(f"Warning: {len(values)} runs is not a multiple of {group_size}.")
    stats = {"mean": [], "std": [], "min": [], "max": []}
    for g in range(n_groups):
        chunk = values[g * group_size:(g + 1) * group_size]
        stats["mean"].append(chunk.mean())
        stats["std"].append(chunk.std())
        stats["min"].append(chunk.min())
        stats["max"].append(chunk.max())
    return {k: np.array(v) for k, v in stats.items()}


for key, ylabel in METRICS.items():
    results = []
    for entry in METHODS:
        values = load_metric(entry["path"], key)
        if values is None:
            print(f"\n{key}: not found in {entry['path']}, skipped.")
            continue
        values = values * SCALE.get(key, 1.0)
        results.append((entry["label"], grouped_stats(values, GROUP_SIZE)))

    if not results:
        continue

    # Print a summary table
    print(f"\n=== {key} ===")
    for label, s in results:
        print(f"{label}:")
        for r, m, sd, mn, mx in zip(OBS_RADIUS, s["mean"], s["std"], s["min"], s["max"]):
            print(f"  r = {r}: mean={m:.4f}  std={sd:.4f}  min={mn:.4f}  max={mx:.4f}")

    # Bar plot of mean +/- std
    n_groups = len(results[0][1]["mean"])
    x = np.arange(n_groups)
    bar_width = 0.8 / len(results)
    fig, ax = plt.subplots(figsize=(1.5 * n_groups + 2, 3))
    for i, (label, s) in enumerate(results):
        offset = (i - (len(results) - 1) / 2) * bar_width
        ax.bar(x + offset, s["mean"], width=bar_width, yerr=s["std"],
               capsize=4, label=label, alpha=0.85)

    x_labels = OBS_RADIUS if len(OBS_RADIUS) == n_groups else x
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=FONT_TICK)
    ax.tick_params(axis='y', labelsize=FONT_TICK)
    ax.set_xlabel('Obstacle Radius', fontsize=FONT_AXIS_LABEL)
    ax.set_ylabel(ylabel, fontsize=FONT_AXIS_LABEL)
    ax.legend(fontsize=FONT_LEGEND)
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'psf_quad_{key}_grouped_compare.png', dpi=100)

plt.show()
print("\nDone")