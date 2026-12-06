from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from tqdm import tqdm

from configs.config import (
    CFG,
    EMOTIONS,
    GENRES,
    AUDIO_FEATURE_COLS,
    PROCESSED_DATA_DIR,
)


class FeatureExtractor:
    """
    Извлекает:
      1) 384-мерные текстовые эмбеддинги (all-MiniLM-L6-v2);
      2) вероятности эмоций и жанров для текстов через Zero-Shot NLI (DeBERTa-v3);
      3) нормализованные 9-мерные акустические векторы Spotify + VA-координаты треков.
    """

    def __init__(self, device: str = CFG.device):
        self.device = device
        self.emotion_names = list(EMOTIONS.keys())
        self.emotion_nli_labels = [EMOTIONS[k][2] for k in self.emotion_names]
        self.emotion_va_matrix = np.array(
            [[EMOTIONS[k][0], EMOTIONS[k][1]] for k in self.emotion_names],
            dtype=np.float32,
        )

        self.genre_names = list(GENRES.keys())
        self.genre_nli_labels = [GENRES[k] for k in self.genre_names]

    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        """Кодирует тексты в L2-нормализованные 384-мерные векторы."""
        print(f"[Features] Извлечение текстовых эмбеддингов ({CFG.text_encoder_name})...")
        model = SentenceTransformer(CFG.text_encoder_name, device=self.device)
        embeddings = model.encode(
            texts,
            batch_size=CFG.feature_batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_tensor=True,
        )
        return embeddings.detach().cpu().float()

    def _run_zero_shot(
        self,
        classifier,
        texts: List[str],
        candidate_labels: List[str],
        hypothesis_template: str,
        desc: str,
    ) -> np.ndarray:
        """Батчевый прогон Zero-Shot NLI и возврат матрицы вероятностей [N, len(labels)]."""
        probs = np.zeros((len(texts), len(candidate_labels)), dtype=np.float32)
        label_to_idx = {lbl: i for i, lbl in enumerate(candidate_labels)}

        batch_size = max(8, CFG.feature_batch_size // 2)
        for start in tqdm(range(0, len(texts), batch_size), desc=desc):
            batch = texts[start : start + batch_size]
            results = classifier(
                batch,
                candidate_labels=candidate_labels,
                hypothesis_template=hypothesis_template,
                multi_label=False,
            )
            if isinstance(results, dict):
                results = [results]

            for offset, res in enumerate(results):
                row_idx = start + offset
                for lbl, score in zip(res["labels"], res["scores"]):
                    probs[row_idx, label_to_idx[lbl]] = float(score)

        # Гарантируем нормировку на 1.0 по строке
        row_sums = probs.sum(axis=1, keepdims=True) + 1e-8
        return probs / row_sums

    def extract_text_nli_probs(
        self, texts: List[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Определяет распределения эмоций [N, 6] и жанров [N, 10] для текстов."""
        print(f"[Features] Zero-Shot классификация текстов ({CFG.nli_model_name})...")
        device_id = 0 if self.device == "cuda" else -1
        classifier = pipeline(
            "zero-shot-classification",
            model=CFG.nli_model_name,
            device=device_id,
        )

        emo_probs = self._run_zero_shot(
            classifier,
            texts,
            self.emotion_nli_labels,
            hypothesis_template="The emotional tone and atmosphere of this story is {}.",
            desc="Zero-Shot Emotions",
        )
        genre_probs = self._run_zero_shot(
            classifier,
            texts,
            self.genre_nli_labels,
            hypothesis_template="This scene would best fit a soundtrack of {}.",
            desc="Zero-Shot Genres",
        )
        return emo_probs, genre_probs

    def encode_audios(self, audios_df: pd.DataFrame) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Возвращает:
          - x_audio: стандартизованные (Z-score) 9-мерные признаки для нейросети;
          - audio_va: сырые координаты [valence, energy] in [0, 1]^2 для VA-сопоставления.
        """
        print("[Features] Нормализация акустических признаков Spotify (9D)...")
        raw_features = audios_df[AUDIO_FEATURE_COLS].values.astype(np.float32)
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(raw_features).astype(np.float32)

        # В Spotify energy выступает прямым акустическим прокси Arousal
        audio_va = audios_df[["valence", "energy"]].values.astype(np.float32)
        audio_va = np.clip(audio_va, 0.0, 1.0)
        return torch.from_numpy(scaled_features), audio_va

    def extract_and_cache(
        self,
        texts_df: pd.DataFrame,
        audios_df: pd.DataFrame,
        force_recompute: bool = False,
    ) -> Dict[str, object]:
        """Извлекает все признаки или загружает их из кэша."""
        cache_path = PROCESSED_DATA_DIR / f"features_cache_n{len(texts_df)}_{len(audios_df)}.pt"
        if cache_path.exists() and not force_recompute:
            print(f"[Features] Загружен кэш признаков: {cache_path}")
            return torch.load(cache_path, weights_only=False)

        texts = texts_df["text"].tolist()
        x_text = self.encode_texts(texts)
        text_emo_probs, text_genre_probs = self.extract_text_nli_probs(texts)
        x_audio, audio_va = self.encode_audios(audios_df)

        # Ожидаемые непрерывные VA-координаты текста как взвешенная сумма эмоций
        text_va = text_emo_probs @ self.emotion_va_matrix

        payload = {
            "x_text": x_text,
            "x_audio": x_audio,
            "text_emo_probs": text_emo_probs,
            "text_genre_probs": text_genre_probs,
            "text_va": text_va,
            "audio_va": audio_va,
        }
        torch.save(payload, cache_path)
        print(f"[Features] Признаки сохранены в кэш: {cache_path}")
        return payload