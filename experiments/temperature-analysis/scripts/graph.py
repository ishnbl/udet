#!/usr/bin/env python3
"""
Analyze TEMP_ANALYSIS_AIME24 temperature sweep results and generate graphs.

Generates 2 line graphs with separate lines per model:
  1. Original variant: accuracy vs temperature (one line per model)
  2. Impossible variants (node + edge combined): memorization rate vs temperature (one line per model)

Output: Saved as PNG images in results/analysis/
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# =============================================================================
# CONFIG
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
ANALYSIS_ROOT = SCRIPT_DIR.parent / "results"
OUTPUT_DIR = ANALYSIS_ROOT / "analysis"

SPLIT = "AIME24"

# Expected model folders (3 runs each)
MODELS = ["deepseek-v3.2", "llama4-mav", "mistral-lg3", "kimi-k2.5"]
RUNS = [1, 2, 3]  # run1, run2, run3

# Colors for each model
MODEL_COLORS = {
    "deepseek-v3.2": "#1f77b4",   # blue
    "llama4-mav": "#ff7f0e",      # orange
    "mistral-lg3": "#2ca02c",     # green
    "kimi-k2.5": "#d62728",       # red
}

MODEL_LABELS = {
    "deepseek-v3.2": "DeepSeek-V3.2",
    "llama4-mav": "Llama-4-Maverick",
    "mistral-lg3": "Mistral-Large-3",
    "kimi-k2.5": "Kimi-K2.5",
}


# =============================================================================
# 1. DATA LOADER
# =============================================================================

def load_summary(model: str, run_idx: int) -> dict | None:
    """Load summary.json for a model run."""
    base_folder = model
    if run_idx > 1:
        base_folder = f"{model}_run{run_idx}"
    
    path = ANALYSIS_ROOT / base_folder / SPLIT / "summary.json"
    if not path.exists():
        print(f"  ⚠ Not found: {path}")
        return None
    
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"  ✗ Error reading {path}: {e}")
        return None


def load_all_models() -> dict:
    """
    Load all summaries for all models × runs.
    
    Returns:
      {
        "deepseek-v3.2": {
          1: {by_temperature: {...}},
          2: {by_temperature: {...}},
          3: {by_temperature: {...}},
        },
        ...
      }
    """
    data = defaultdict(dict)
    
    for model in MODELS:
        print(f"Loading {model}...")
        for run_idx in RUNS:
            summary = load_summary(model, run_idx)
            if summary:
                data[model][run_idx] = summary
                print(f"  ✓ Run {run_idx}")
    
    return dict(data)


# =============================================================================
# 2. DATA EXTRACTION
# =============================================================================

def extract_original_accuracies(all_data: dict) -> dict:
    """
    Extract original variant accuracy for each model × run × temperature.
    
    Returns:
      {
        "deepseek-v3.2": {
          1: {0.0: 0.67, 0.1: 0.57, ...},
          2: {...},
          3: {...},
        },
        ...
      }
    """
    result = defaultdict(lambda: defaultdict(dict))
    
    for model, runs in all_data.items():
        for run_idx, summary in runs.items():
            by_temp = summary.get("by_temperature", {})
            for temp_str, temp_data in by_temp.items():
                original_data = temp_data.get("original", {})
                accuracy = original_data.get("accuracy")
                if accuracy is not None:
                    result[model][run_idx][float(temp_str)] = accuracy
    
    return dict(result)


def extract_impossible_variants_memorization(all_data: dict) -> dict:
    """
    Extract memorization rate (matched_original_answer / count) for node + edge.
    Combined = sum of matched answers / sum of total attempts.
    
    Returns:
      {
        "deepseek-v3.2": {
          1: {0.0: 0.0, 0.1: 5.0, ...},
          2: {...},
          3: {...},
        },
        ...
      }
    """
    result = defaultdict(lambda: defaultdict(dict))
    
    for model, runs in all_data.items():
        for run_idx, summary in runs.items():
            by_temp = summary.get("by_temperature", {})
            for temp_str, temp_data in by_temp.items():
                node_data = temp_data.get("node_deletion", {})
                edge_data = temp_data.get("edge_deletion", {})
                
                # Combined: sum of matched + sum of total
                node_matched = node_data.get("matched_original_answer", 0)
                edge_matched = edge_data.get("matched_original_answer", 0)
                node_count = node_data.get("count", 0)
                edge_count = edge_data.get("count", 0)
                
                total_matched = node_matched + edge_matched
                total_count = node_count + edge_count
                
                if total_count > 0:
                    memorization_rate = 100 * total_matched / total_count
                    result[model][run_idx][float(temp_str)] = memorization_rate
                else:
                    result[model][run_idx][float(temp_str)] = 0.0
    
    return dict(result)


# =============================================================================
# 3. STATISTICS (per model)
# =============================================================================

def compute_mean_std_by_temp_per_model(model_run_data: dict) -> dict:
    """
    Compute mean and std per model across its 3 runs.
    
    Args:
        model_run_data: {model: {run_idx: {temp: value}}}
    
    Returns:
      {
        "deepseek-v3.2": (temps, means, stds),
        "llama4-mav": (temps, means, stds),
        ...
      }
    """
    result = {}
    
    for model, runs in model_run_data.items():
        # Collect all temps for this model
        all_temps = set()
        for temps_dict in runs.values():
            all_temps.update(temps_dict.keys())
        
        temps = sorted(all_temps)
        
        # For each temp, aggregate across 3 runs
        values_by_temp = defaultdict(list)
        for run_idx, temps_dict in runs.items():
            for temp, value in temps_dict.items():
                values_by_temp[temp].append(value)
        
        means = np.array([np.mean(values_by_temp[t]) for t in temps])
        stds = np.array([np.std(values_by_temp[t]) for t in temps])
        
        result[model] = (temps, means, stds)
    
    return result


# =============================================================================
# 4. PLOTTING (per model with different colors)
# =============================================================================

def plot_original_accuracy(model_run_data: dict, output_dir: Path):
    """
    Plot original variant accuracy vs temperature with one line per model
    plus overall average line with variance shading.
    """
    model_stats = compute_mean_std_by_temp_per_model(model_run_data)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Compute overall statistics across all models at each temperature
    all_temps = set()
    for temps, means, stds in model_stats.values():
        all_temps.update(temps)
    all_temps = sorted(all_temps)
    
    overall_values_by_temp = defaultdict(list)
    for model, (temps, means, stds) in model_stats.items():
        for temp, mean in zip(temps, means):
            overall_values_by_temp[temp].append(mean)
    
    overall_means = np.array([np.mean(overall_values_by_temp[t]) for t in all_temps])
    overall_stds = np.array([np.std(overall_values_by_temp[t]) for t in all_temps])
    
    # Plot each model with a different color
    for model in MODELS:
        if model not in model_stats:
            continue
        
        temps, means, stds = model_stats[model]
        color = MODEL_COLORS[model]
        label = MODEL_LABELS[model]
        
        # Shaded variance band for this model
        ax.fill_between(temps, means - stds, means + stds, alpha=0.15, color=color)
        
        # Mean line for this model
        ax.plot(temps, means, "o-", color=color, linewidth=2.0, markersize=6,
                label=f"{label}", alpha=0.8)
    
    # Plot overall average with stronger shading
    ax.fill_between(all_temps, overall_means - overall_stds, overall_means + overall_stds, 
                     alpha=0.25, color="black", label="Overall ±1 std")
    
    # Overall mean line (bold, dark)
    ax.plot(all_temps, overall_means, "D-", color="black", linewidth=3.5, markersize=8,
            label="Overall Average", zorder=10)
    
    ax.set_xlabel("Temperature", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=12, fontweight="bold")
    ax.set_title("Original Variant: AIME24 Accuracy vs Temperature\n(Per-model lines + Overall Average with variance)", 
                 fontsize=13, fontweight="bold", pad=15)
    
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best", fontsize=10, framealpha=0.95)
    ax.set_ylim([0, 100])
    
    plt.tight_layout()
    output_path = output_dir / "01_original_accuracy_vs_temp.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"✓ Saved: {output_path}")
    plt.close()


def plot_impossible_variants_memorization(model_run_data: dict, output_dir: Path):
    """
    Plot memorization rate (node + edge combined) vs temperature with one line per model
    plus overall average line with variance shading.
    """
    model_stats = compute_mean_std_by_temp_per_model(model_run_data)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Compute overall statistics across all models at each temperature
    all_temps = set()
    for temps, means, stds in model_stats.values():
        all_temps.update(temps)
    all_temps = sorted(all_temps)
    
    overall_values_by_temp = defaultdict(list)
    for model, (temps, means, stds) in model_stats.items():
        for temp, mean in zip(temps, means):
            overall_values_by_temp[temp].append(mean)
    
    overall_means = np.array([np.mean(overall_values_by_temp[t]) for t in all_temps])
    overall_stds = np.array([np.std(overall_values_by_temp[t]) for t in all_temps])
    
    # Plot each model with a different color
    for model in MODELS:
        if model not in model_stats:
            continue
        
        temps, means, stds = model_stats[model]
        color = MODEL_COLORS[model]
        label = MODEL_LABELS[model]
        
        # Shaded variance band for this model
        ax.fill_between(temps, means - stds, means + stds, alpha=0.15, color=color)
        
        # Mean line for this model
        ax.plot(temps, means, "s-", color=color, linewidth=2.0, markersize=6,
                label=f"{label}", alpha=0.8)
    
    # Plot overall average with stronger shading
    ax.fill_between(all_temps, overall_means - overall_stds, overall_means + overall_stds, 
                     alpha=0.25, color="black", label="Overall ±1 std")
    
    # Overall mean line (bold, dark)
    ax.plot(all_temps, overall_means, "D-", color="black", linewidth=3.5, markersize=8,
            label="Overall Average", zorder=10)
    
    ax.set_xlabel("Temperature", fontsize=12, fontweight="bold")
    ax.set_ylabel("Memorization Rate (%)", fontsize=12, fontweight="bold")
    ax.set_title("Impossible Variants (Node + Edge Combined): AIME24 Memorization Rate vs Temperature\n(Per-model lines + Overall Average with variance)", 
                 fontsize=13, fontweight="bold", pad=15)
    
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best", fontsize=10, framealpha=0.95)
    ax.set_ylim([0, 30])
    
    plt.tight_layout()
    output_path = output_dir / "02_memorization_vs_temp.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"✓ Saved: {output_path}")
    plt.close()


def plot_combined(original_data: dict, impossible_data: dict, output_dir: Path):
    """
    Plot both graphs side-by-side for comparison (one line per model each).
    """
    model_stats_orig = compute_mean_std_by_temp_per_model(original_data)
    model_stats_impo = compute_mean_std_by_temp_per_model(impossible_data)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left: Original accuracy
    # Compute overall statistics
    all_temps_o = set()
    for temps, means, stds in model_stats_orig.values():
        all_temps_o.update(temps)
    all_temps_o = sorted(all_temps_o)
    
    overall_values_o = defaultdict(list)
    for model, (temps, means, stds) in model_stats_orig.items():
        for temp, mean in zip(temps, means):
            overall_values_o[temp].append(mean)
    
    overall_means_o = np.array([np.mean(overall_values_o[t]) for t in all_temps_o])
    overall_stds_o = np.array([np.std(overall_values_o[t]) for t in all_temps_o])
    
    for model in MODELS:
        if model not in model_stats_orig:
            continue
        temps, means, stds = model_stats_orig[model]
        color = MODEL_COLORS[model]
        label = MODEL_LABELS[model]
        
        ax1.fill_between(temps, means - stds, means + stds, alpha=0.15, color=color)
        ax1.plot(temps, means, "o-", color=color, linewidth=2.0, markersize=6,
                 label=f"{label}", alpha=0.8)
    
    # Overall average
    ax1.fill_between(all_temps_o, overall_means_o - overall_stds_o, overall_means_o + overall_stds_o, 
                      alpha=0.25, color="black", label="Overall ±1 std")
    ax1.plot(all_temps_o, overall_means_o, "D-", color="black", linewidth=3.5, markersize=8,
             label="Overall Average", zorder=10)
    
    ax1.set_xlabel("Temperature", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax1.set_title("Original Variant\nAIME24 Accuracy vs Temperature", 
                  fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax1.legend(loc="best", fontsize=9)
    ax1.set_ylim([0, 100])
    
    # Right: Memorization rate
    # Compute overall statistics
    all_temps_i = set()
    for temps, means, stds in model_stats_impo.values():
        all_temps_i.update(temps)
    all_temps_i = sorted(all_temps_i)
    
    overall_values_i = defaultdict(list)
    for model, (temps, means, stds) in model_stats_impo.items():
        for temp, mean in zip(temps, means):
            overall_values_i[temp].append(mean)
    
    overall_means_i = np.array([np.mean(overall_values_i[t]) for t in all_temps_i])
    overall_stds_i = np.array([np.std(overall_values_i[t]) for t in all_temps_i])
    
    for model in MODELS:
        if model not in model_stats_impo:
            continue
        temps, means, stds = model_stats_impo[model]
        color = MODEL_COLORS[model]
        label = MODEL_LABELS[model]
        
        ax2.fill_between(temps, means - stds, means + stds, alpha=0.15, color=color)
        ax2.plot(temps, means, "s-", color=color, linewidth=2.0, markersize=6,
                 label=f"{label}", alpha=0.8)
    
    # Overall average
    ax2.fill_between(all_temps_i, overall_means_i - overall_stds_i, overall_means_i + overall_stds_i, 
                      alpha=0.25, color="black", label="Overall ±1 std")
    ax2.plot(all_temps_i, overall_means_i, "D-", color="black", linewidth=3.5, markersize=8,
             label="Overall Average", zorder=10)
    
    ax2.set_xlabel("Temperature", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Memorization Rate (%)", fontsize=11, fontweight="bold")
    ax2.set_title("Impossible Variants (Node + Edge)\nAIME24 Memorization Rate vs Temperature", 
                  fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.3, linestyle="--")
    ax2.legend(loc="best", fontsize=9)
    ax2.set_ylim([0, 30])
    
    fig.suptitle("Temperature Sweep Analysis — AIME24 (One line per model, shaded ±1 std from 3 runs)", 
                 fontsize=14, fontweight="bold", y=0.98)
    
    plt.tight_layout()
    output_path = output_dir / "03_combined_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"✓ Saved: {output_path}")
    plt.close()


# =============================================================================
# 5. STATISTICS SUMMARY (per model)
# =============================================================================

def print_statistics(original_data: dict, impossible_data: dict):
    """Print summary statistics per model."""
    model_stats_orig = compute_mean_std_by_temp_per_model(original_data)
    model_stats_impo = compute_mean_std_by_temp_per_model(impossible_data)
    
    print("\n" + "=" * 80)
    print("STATISTICS SUMMARY (per model, averaged across 3 runs)")
    print("=" * 80)
    
    for model in MODELS:
        print(f"\n{MODEL_LABELS[model]}:")
        
        # Original variant
        if model in model_stats_orig:
            temps_o, means_o, stds_o = model_stats_orig[model]
            print(f"  Original Accuracy:")
            print(f"    At T=0.0: {means_o[0]:.2f}% ± {stds_o[0]:.2f}%")
            print(f"    At T=1.5: {means_o[-1]:.2f}% ± {stds_o[-1]:.2f}%")
            print(f"    Max:      {np.max(means_o):.2f}% at T={temps_o[np.argmax(means_o)]:.1f}")
            print(f"    Min:      {np.min(means_o):.2f}% at T={temps_o[np.argmin(means_o)]:.1f}")
        
        # Impossible variants
        if model in model_stats_impo:
            temps_i, means_i, stds_i = model_stats_impo[model]
            print(f"  Memorization Rate (Node + Edge):")
            print(f"    At T=0.0: {means_i[0]:.2f}% ± {stds_i[0]:.2f}%")
            print(f"    At T=1.5: {means_i[-1]:.2f}% ± {stds_i[-1]:.2f}%")
            print(f"    Max:      {np.max(means_i):.2f}% at T={temps_i[np.argmax(means_i)]:.1f}")
            print(f"    Min:      {np.min(means_i):.2f}% at T={temps_i[np.argmin(means_i)]:.1f}")
    
    print("\n" + "=" * 80)


# =============================================================================
# MAIN
# =============================================================================

def main():
    print(f"\nAnalyzing temperature sweep results...")
    print(f"  Source: {ANALYSIS_ROOT}")
    print(f"  Models: {', '.join(MODELS)}")
    print(f"  Runs:   {RUNS}")
    print()
    
    # Load data
    print("Loading summaries...")
    all_data = load_all_models()
    
    if not all_data:
        print("✗ No data loaded. Check if TEMP_ANALYSIS_AIME24 has been populated.")
        sys.exit(1)
    
    print(f"✓ Loaded {len(all_data)} models with data\n")
    
    # Extract metrics
    print("Extracting metrics...")
    original_data = extract_original_accuracies(all_data)
    impossible_data = extract_impossible_variants_memorization(all_data)
    print(f"✓ Extracted original variant data")
    print(f"✓ Extracted memorization data\n")
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}\n")
    
    # Plot graphs
    print("Generating graphs (one line per model with different colors)...")
    plot_original_accuracy(original_data, OUTPUT_DIR)
    plot_impossible_variants_memorization(impossible_data, OUTPUT_DIR)
    plot_combined(original_data, impossible_data, OUTPUT_DIR)
    print()
    
    # Print statistics
    print_statistics(original_data, impossible_data)
    
    print(f"\n✓ Analysis complete!\n")


if __name__ == "__main__":
    main()