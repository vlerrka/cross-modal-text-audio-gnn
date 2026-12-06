# cross-modal-text-audio-gnn

Курсовая работа на тему: **«Исследование методов кросс-модального сопоставления текстовой и аудиоинформации с применением мультимодальных графов»**.

## Постановка задачи
Автоматический подбор подходящего инструментального музыкального сопровождения (саундтрека) к художественному тексту или сцене на основе совпадения **эмоциональной атмосферы** в пространстве *Valence–Arousal* и **жанровой стилистики**.

## Архитектура проекта
- **Гетерогенный граф (`HeteroData`, PyTorch Geometric):**
  - 4 типа узлов: `text` (эмбеддинги `all-MiniLM-L6-v2`, 384d), `audio` (нормализованные акустические признаки Spotify, 9d), `emotion` (6 состояний в координатах $(Valence, Arousal) \in [0,1]^2$), `genre` (10 жанров, One-Hot).
  - Связи: `text -> emotion`, `text -> genre` (Zero-Shot NLI на `DeBERTa-v3`), `audio -> emotion` (близость в VA-пространстве), `audio -> genre`, а также целевые связи `text <-> audio` (*Silver Standard*).
- **Модель (`HeteroCrossModalGNN`):**
  - Проекция признаков в общее латентное пространство (`hidden_dim = 128`).
  - 2 слоя `HeteroConv` на базе `GATv2Conv` (4 головы внимания) + Residual Connections + `LayerNorm`.
  - Декодер предсказания связей (*Link Prediction*) со скалярным произведением и `BCEWithLogitsLoss`.
- **Сравнение моделей:** `CLAP (Zero-Shot)`, `Dual-Encoder MLP`, `GNN (Ablation без Emotion/Genre)`, `Hetero-GNN (Full)` + тест устойчивости к холодному старту (*Cold Start*).
- **Метрики:** `MRR`, `Hits@1`, `Hits@5`, `Hits@10`, `ROC-AUC`.

## Структура репозитория
- `configs/` — конфигурация данных, эмоций (VA), жанров и гиперпараметров;
- `src/data/` — загрузка датасетов, извлечение признаков и сборка графа;
- `src/models/` — реализация `HeteroCrossModalGNN`, `DualEncoderMLP` и обёртки `CLAP`;
- `src/evaluation/` — метрики ранжирования, эксперименты Ablation и Cold Start;
- `src/utils/` — вспомогательные утилиты (seed, графики);
- `scripts/` — скрипты запуска полного пайплайна.

## Быстрый старт
```bash
pip install -r requirements.txt
python scripts/run_build_graph.py
python scripts/run_experiments.py
