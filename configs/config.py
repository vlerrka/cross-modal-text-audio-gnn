from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import torch


# Корневые пути проекта
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Автоматическое создание директорий при импорте конфига
for _dir in [RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, FIGURES_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


def get_device() -> str:
    """Автоматически выбирает лучшее доступное устройство (CUDA -> MPS -> CPU)."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# 6 базовых эмоций в двумерном пространстве Рассела: (Valence, Arousal) in [0, 1]^2
# Ключ — имя концепта, значение — (Valence, Arousal, формулировка для Zero-Shot NLI)
EMOTIONS: Dict[str, Tuple[float, float, str]] = {
    "joyful": (0.85, 0.75, "joyful, happy and uplifting"),
    "calm": (0.75, 0.20, "calm, peaceful and serene"),
    "sad": (0.20, 0.25, "sad, melancholic and sorrowful"),
    "fearful": (0.15, 0.75, "dark, fearful and suspenseful"),
    "angry": (0.15, 0.90, "angry, aggressive and intense"),
    "epic": (0.75, 0.85, "epic, grand and inspiring"),
}

# 10 музыкальных жанров (подтверждённые в Spotify dataset + их описания для NLI текста)
GENRES: Dict[str, str] = {
    "ambient": "ambient atmospheric background music",
    "classical": "classical orchestral symphony music",
    "piano": "solo piano instrumental music",
    "acoustic": "gentle acoustic guitar music",
    "electronic": "electronic synthesizer music",
    "jazz": "jazz instrumental music",
    "folk": "folk traditional acoustic music",
    "rock": "energetic rock guitar music",
    "metal": "heavy aggressive metal music",
    "chill": "chill relaxing downtempo music",
}

# 9 акустических признаков Spotify для узлов audio
AUDIO_FEATURE_COLS: List[str] = [
    "valence",
    "energy",
    "danceability",
    "acousticness",
    "instrumentalness",
    "liveness",
    "speechiness",
    "loudness",
    "tempo",
]


@dataclass
class Config:
    # Воспроизводимость и устройство
    seed: int = 42
    device: str = field(default_factory=get_device)

    # Датасеты (Hugging Face)
    text_dataset_name: str = "euclaise/writingprompts"
    audio_dataset_name: str = "maharshipandya/spotify-tracks-dataset"
    musiccaps_dataset_name: str = "google/MusicCaps"

    # Объём выборки и фильтры
    # Для быстрого теста на CPU можно поставить 400; для основных экспериментов — 1000..1500
    num_texts: int = 1000
    num_audios: int = 1000
    min_text_chars: int = 180
    max_text_chars: int = 1200
    instrumentalness_threshold: float = 0.7

    # Предобученные модели извлечения признаков
    text_encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    nli_model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    clap_model_name: str = "laion/clap-htsat-unfused"
    feature_batch_size: int = 32

    # Параметры построения графа и Silver Standard (защита от тривиальной круговой логики)
    # В граф кладём топ-k дискретных связей, а целевые пары matches строим по непрерывному VA+Genre скору
    top_k_text_emotions: int = 1
    top_k_text_genres: int = 2
    top_k_audio_emotions: int = 1
    silver_matches_per_text: int = 5
    silver_va_weight: float = 0.65
    silver_genre_weight: float = 0.35

    # Разбиение данных (RandomLinkSplit)
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    neg_sampling_ratio: float = 1.0

    # Архитектура HeteroCrossModalGNN и DualEncoderMLP
    hidden_dim: int = 128
    num_gnn_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.25

    # Обучение
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 80
    patience: int = 15

    # Пути к артефактам
    graph_path: Path = PROCESSED_DATA_DIR / "literary_soundtrack_graph.pt"
    texts_meta_path: Path = PROCESSED_DATA_DIR / "texts_meta.csv"
    audios_meta_path: Path = PROCESSED_DATA_DIR / "audios_meta.csv"
    metrics_output_path: Path = RESULTS_DIR / "experiment_metrics.json"


CFG = Config()