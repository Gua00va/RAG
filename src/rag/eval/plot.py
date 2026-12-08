import json
import os
import matplotlib.pyplot as plt
import seaborn as sns


def plot_performance(results_folder="evaluation/json_results", include_methods=None, colors=None):
    default_colors = ["skyblue", "lightgreen", "salmon"]
    
    if colors is None:
        colors = default_colors

    results = []
    for filename in os.listdir(results_folder):
        if filename.endswith(".json"):
            file_path = os.path.join(results_folder, filename)
            with open(file_path) as f:
                try:
                    data = json.load(f)
                    if "name" not in data:
                        print(f"Warning: {filename} does not include a 'name field. Skipping...'")
                        continue
                    if include_methods is None or data["name"] in include_methods:
                        results.append(data)
                except json.JSONDecodeError:
                    print(f"Warning : {filename} is not a valid JSON file. Skipping...")

    if not results:
        print("No JSON files found with matching 'name' fields")
        return                

    required_mertics = [
        "average_precision",
        "average_recall",
        "average_f1",
        "average_mrr",
        "end_to_end_accuracy"
    ]

    for result in results.copy():
        if not all(metric in result for metric in required_mertics):
            print(f"Warning: {result['name']} is missing some required metrics. Skipping...")
            results.remove(result)

    if not results:
        print("No valid results remaining after validation")
        return

    results.sort(key=lambda x: x["end_to_end_accuracy"])

    methods = [result["name"] for result in results]
    metrics = required_mertics

    plt.figure(figsize=(14,6))
    sns.set_style("whitegrid")

    x = range(len(metrics))
    width = 0.8 / len(results)

    num_methods = len(methods)
    color_palette = colors[:num_methods] + sns.color_palette("husl", max(num_methods - len(colors), 0))
    
    for i, (result, color) in enumerate(zip(results, color_palette, strict=False)):
        values = [result[metric] for metric in metrics]
        offset = (i - len(results) / 2 + 0.5) * width
        bars = plt.bar([xi + offset for xi in x], values, width, label=result["name"], color=color)
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    plt.xlabel("Metrics", fontsize=12)
    plt.ylabel("Values", fontsize=12)
    plt.title("RAG Performance Metrics (Sorted by End-to-End Accuracy)", fontsize=16)
    plt.xticks(x, metrics, rotation=45, ha="right")
    plt.legend(title="Methods", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig("evaluation/performance.png", dpi=150)
    plt.show() 