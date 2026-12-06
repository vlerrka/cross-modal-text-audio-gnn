import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))

from configs.config import CFG, RESULTS_DIR
from src.utils.seed import set_seed
from src.utils.plotting import plot_training_curves
from src.evaluation.ablation import run_full_benchmark, run_cold_start_benchmark


def main():
    parser = argparse.ArgumentParser(description="Запуск экспериментов курсовой работы")
    parser.add_argument(
        "--skip-clap",
        action="store_true",
        help="Пропустить CLAP Zero-Shot",
    )
    args = parser.parse_args()

    set_seed(CFG.seed)

    if not CFG.graph_path.exists():
        raise FileNotFoundError(
            f"Граф не найден по пути {CFG.graph_path}. Сначала запусти: python scripts/run_build_graph.py"
        )

    print(f"[Exp] Загрузка графа: {CFG.graph_path}")
    graph = torch.load(CFG.graph_path, weights_only=False)
    texts_df = pd.read_csv(CFG.texts_meta_path)
    audios_df = pd.read_csv(CFG.audios_meta_path)

    print("\n=== ЭТАП 1: Основной эксперимент (4 модели на едином test split) ===")
    main_results = run_full_benchmark(
        graph=graph,
        texts_df=texts_df,
        audios_df=audios_df,
        run_clap=not args.skip_clap,
    )

    print("\n=== ЭТАП 2: Тест на холодный старт (Cold Start, 15% новых текстов) ===")
    cold_results = run_cold_start_benchmark(graph=graph, cold_ratio=0.15)

    clean_main = [{k: v for k, v in r.items() if k != "history"} for r in main_results]
    df_main = pd.DataFrame(clean_main)
    df_cold = pd.DataFrame(cold_results)

    df_main.to_csv(RESULTS_DIR / "main_benchmark.csv", index=False)
    df_cold.to_csv(RESULTS_DIR / "cold_start_benchmark.csv", index=False)

    with open(CFG.metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(
            {"main_benchmark": clean_main, "cold_start_benchmark": cold_results},
            f,
            ensure_ascii=False,
            indent=2,
        )

    plot_training_curves(main_results)

    print("\n=== ИТОГОВАЯ ТАБЛИЦА (Основной эксперимент) ===")
    print(df_main.to_string(index=False))
    print("\n=== ИТОГОВАЯ ТАБЛИЦА (Cold Start) ===")
    print(df_cold.to_string(index=False))


if __name__ == "__main__":
    main()