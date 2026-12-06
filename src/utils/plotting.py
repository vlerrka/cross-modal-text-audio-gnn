from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np

from configs.config import FIGURES_DIR


def plot_training_curves(results: List[Dict[str, object]]) -> None:
    """Строит графики Train InfoNCE Loss и Val ROC-AUC по эпохам для обучаемых моделей."""
    trainable = [r for r in results if r.get("history") is not None]
    if not trainable:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)

    for res in trainable:
        hist = res["history"]
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        axes[0].plot(epochs, hist["train_loss"], label=res["model"], linewidth=1.8)
        axes[1].plot(epochs, hist["val_auc"], label=res["model"], linewidth=1.8)

    axes[0].set_title("Динамика функции потерь (Train InfoNCE Loss)")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("InfoNCE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Качество на валидации (Val ROC-AUC)")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    out_path = FIGURES_DIR / "training_curves.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] График обучения сохранён: {out_path}")


def plot_benchmark_bars(
    results: List[Dict[str, object]],
    filename: str = "model_comparison.png",
    title: str = "Сравнение моделей по метрикам ранжирования (Text-to-Audio Retrieval)",
) -> None:
    """Строит столбчатую диаграмму сравнения MRR и Hits@1,5,10 для всех моделей."""
    metric_keys = ["MRR", "Hits@1", "Hits@5", "Hits@10"]
    models = [r["model"] for r in results]
    x = np.arange(len(metric_keys))
    width = 0.8 / max(1, len(models))

    fig, ax = plt.subplots(figsize=(11.0, 5.2), dpi=150)
    palette = ["#7f8c8d", "#3498db", "#9b59b6", "#e67e22", "#2ecc71"]

    for idx, res in enumerate(results):
        vals = [res.get(m, 0.0) for m in metric_keys]
        offset = (idx - (len(models) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=res["model"],
            color=palette[idx % len(palette)],
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.012,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_keys, fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Значение метрики", fontsize=11)
    ax.set_title(title, fontsize=12, pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    out_path = FIGURES_DIR / filename
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Диаграмма сравнения сохранена: {out_path}")