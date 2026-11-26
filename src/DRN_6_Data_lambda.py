import json
import numpy as np
import matplotlib.pyplot as plt

GROUP_SIZE = 10

# Actual x-axis values swept in your batch runner, one per group,
# in the same order the runs were generated (must match the number of groups).
RATIOS = [10, 100, 1000]

# ── Config: one entry per METHOD being compared ─────────────────────
METHODS = [
    # {"path": "psf_quad_results_GenPASF_ratio_0.jsonl"},
    # {"path": "psf_quad_results_baseline_org.jsonl", "label": "Standard"},
    {"path": "psf_quad_results_LMD_sim.jsonl"},
]

# ── Font size config ─────────────────────────────────────────────────
FONT_LEGEND = 12
FONT_AXIS_LABEL = 13
FONT_TICK = 11

# ── Point/line style config ─────────────────────────────────────────
POINT_SIZE = 25
POINT_ALPHA = 0.5
POINT_JITTER = 0.06   # horizontal jitter so overlapping points are visible
LINE_WIDTH = 2
MEAN_MARKER_SIZE = 8


def load_rewards(path):
    with open(path) as f:
        results = [json.loads(line) for line in f]
    return np.array([r['episode_reward'] for r in results])


def grouped_values(rewards, group_size):
    """Return per-group raw value arrays, means, and labels (no std needed)."""
    n_runs = len(rewards)
    n_full_groups = n_runs // group_size
    remainder = n_runs % group_size
    if remainder:
        print(f"Warning: {n_runs} runs is not a multiple of {group_size}; "
              f"last {remainder} run(s) will form a smaller final group.")
    n_groups = n_full_groups + (1 if remainder else 0)

    groups = []
    means = np.zeros(n_groups)
    labels = []
    for g in range(n_groups):
        start = g * group_size
        end = min(start + group_size, n_runs)
        chunk = rewards[start:end]
        groups.append(chunk)
        means[g] = chunk.mean()
        labels.append(f"{start}-{end-1}")
    return groups, means, labels


# ── Load and group each file ────────────────────────────────────────
all_groups, all_means, all_labels = [], [], []
for entry in METHODS:
    rewards = load_rewards(entry["path"])
    groups, means, labels = grouped_values(rewards, GROUP_SIZE)
    all_groups.append(groups)
    all_means.append(means)
    all_labels.append(labels)
    label = entry.get("label", entry["path"])
    print(f"\n{label} ({entry['path']}):")
    for lbl, g in zip(labels, groups):
        print(f"  Runs {lbl}: mean={g.mean():.3f}  std={g.std():.3f}  n={len(g)}")

n_groups = max(len(m) for m in all_means)
x = np.arange(n_groups)

if len(RATIOS) == n_groups:
    x_labels = RATIOS
else:
    print(f"Warning: RATIOS has {len(RATIOS)} entries but there are "
          f"{n_groups} groups; falling back to run-range labels.")
    x_labels = max(all_labels, key=len)

n_files = len(METHODS)
rng = np.random.default_rng(0)  # for jitter, fixed for reproducibility

fig, ax = plt.subplots(figsize=(1.5 * n_groups + 2, 4))

colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

for i, entry in enumerate(METHODS):
    groups = all_groups[i]
    means = all_means[i]
    color = colors[i % len(colors)]
    label = "" # entry.get("label", entry["path"])

    # small per-method x offset so multiple methods don't overlap
    offset = (i - (n_files - 1) / 2) * (0.3 if n_files > 1 else 0.0)

    # scatter every individual run's value, with jitter, per group
    for g_idx, chunk in enumerate(groups):
        jitter = rng.uniform(-POINT_JITTER, POINT_JITTER, size=len(chunk))
        ax.scatter(np.full(len(chunk), x[g_idx] + offset) + jitter, chunk,
                   color=color, alpha=POINT_ALPHA, s=POINT_SIZE, zorder=3,
                   label=None)

    # pad means if this method has fewer groups
    means_plot = means
    if len(means_plot) < n_groups:
        pad = n_groups - len(means_plot)
        means_plot = np.concatenate([means_plot, np.full(pad, np.nan)])

    # line connecting the group means
    ax.plot(x + offset, means_plot, color=color, linewidth=LINE_WIDTH,
             marker='o', markersize=MEAN_MARKER_SIZE, zorder=4, label=label)

ax.set_xticks(x)
ax.set_xticklabels(x_labels, fontsize=FONT_TICK)
ax.tick_params(axis='y', labelsize=FONT_TICK)
ax.set_xlabel(r'Ratio $\lambda_1/\lambda_2$', fontsize=FONT_AXIS_LABEL)
ax.set_ylabel('Episode Return', fontsize=FONT_AXIS_LABEL)
ax.legend(fontsize=FONT_LEGEND)
ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('psf_quad_mean_scatter_grouped_compare.png', dpi=100)
plt.show()
print("\nDone")