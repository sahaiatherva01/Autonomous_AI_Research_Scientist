"""
Charts from experiment metrics - a static PNG (for embedding in the generated
paper) and an interactive HTML version (for the dashboard), from the same data.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display server in a backend process
import matplotlib.pyplot as plt
import plotly.graph_objects as go


def plot_iteration_metrics(iteration_metrics: list[dict], metric_name: str, output_dir: str = "./artifacts") -> dict:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    iterations = [m["iteration"] for m in iteration_metrics]
    values = [m.get(metric_name) for m in iteration_metrics]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(iterations, values, marker="o")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(metric_name)
    ax.set_title(f"{metric_name} across iterations")
    ax.grid(True, alpha=0.3)
    png_path = f"{output_dir}/{metric_name}_iterations.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    html_fig = go.Figure(data=go.Scatter(x=iterations, y=values, mode="lines+markers"))
    html_fig.update_layout(title=f"{metric_name} across iterations", xaxis_title="Iteration", yaxis_title=metric_name)
    html_path = f"{output_dir}/{metric_name}_iterations.html"
    html_fig.write_html(html_path)

    return {"png": png_path, "html": html_path}
