import sys
from pathlib import Path

# Добавляем корень проекта в PYTHONPATH при запуске из scripts/
sys.path.append(str(Path(__file__).resolve().parent.parent))

from configs.config import CFG
from src.utils.seed import set_seed
from src.data.load_datasets import load_all_data
from src.data.extract_features import FeatureExtractor
from src.data.build_graph import build_hetero_graph


def main():
    set_seed(CFG.seed)
    print(f"[Run] Устройство: {CFG.device}")
    print(f"[Run] Выборка: {CFG.num_texts} текстов x {CFG.num_audios} треков")

    texts_df, audios_df = load_all_data()
    extractor = FeatureExtractor(device=CFG.device)
    features = extractor.extract_and_cache(texts_df, audios_df)

    graph = build_hetero_graph(texts_df, audios_df, features, save_artifacts=True)

    print("\n=== Сводка по построенному графу HeteroData ===")
    print(graph)
    print("Типы узлов:", graph.node_types)
    print("Типы рёбер:", graph.edge_types)


if __name__ == "__main__":
    main()