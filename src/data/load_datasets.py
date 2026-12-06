import re
from typing import Tuple
import numpy as np
import pandas as pd
from datasets import load_dataset

from configs.config import CFG, GENRES, AUDIO_FEATURE_COLS


def _clean_text(text: str) -> str:
    """Очищает художественный текст от лишних переносов строк и служебных тегов."""
    text = re.sub(r"\[.*?\]", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_literary_texts(
    num_texts: int = CFG.num_texts,
    seed: int = CFG.seed,
) -> pd.DataFrame:
    """
    Загружает и фильтрует художественные фрагменты из euclaise/writingprompts.
    Берётся вступительная часть истории (до max_text_chars символов),
    достаточная для определения атмосферы сцены.
    """
    print(f"[Data] Загрузка текстов из '{CFG.text_dataset_name}'...")
    # Берём с запасом, чтобы хватило после фильтрации по длине
    stream_limit = max(num_texts * 6, 5000)
    ds = load_dataset(CFG.text_dataset_name, split=f"train[:{stream_limit}]")

    records = []
    for idx, row in enumerate(ds):
        story = _clean_text(row.get("story", ""))
        prompt = _clean_text(row.get("prompt", ""))
        if len(story) < CFG.min_text_chars:
            continue

        # Обрезаем длинные рассказы по границе предложения/слова, сохраняя сцену целиком
        excerpt = story[: CFG.max_text_chars]
        if len(story) > CFG.max_text_chars and " " in excerpt:
            excerpt = excerpt.rsplit(" ", 1)[0] + "..."

        records.append(
            {
                "text_id": len(records),
                "source_idx": idx,
                "prompt": prompt[:250],
                "text": excerpt,
                "char_len": len(excerpt),
            }
        )

    df = pd.DataFrame(records)
    if len(df) > num_texts:
        df = df.sample(n=num_texts, random_state=seed).reset_index(drop=True)
        df["text_id"] = np.arange(len(df))

    print(f"[Data] Подготовлено художественных фрагментов: {len(df)}")
    return df


def load_instrumental_tracks(
    num_audios: int = CFG.num_audios,
    seed: int = CFG.seed,
) -> pd.DataFrame:
    """
    Загружает треки из maharshipandya/spotify-tracks-dataset,
    фильтрует инструментальные композиции (instrumentalness > 0.7)
    по целевым 10 жанрам и дедуплицирует по track_id.
    """
    print(f"[Data] Загрузка треков из '{CFG.audio_dataset_name}'...")
    ds = load_dataset(CFG.audio_dataset_name, split="train")
    df = ds.to_pandas()

    target_genres = set(GENRES.keys())
    df = df[df["track_genre"].isin(target_genres)].copy()
    df = df[df["instrumentalness"] > CFG.instrumentalness_threshold].copy()
    df = df.dropna(subset=["track_id", "track_name", "artists"] + AUDIO_FEATURE_COLS)

    # Один track_id может встречаться под несколькими жанрами — объединяем жанры в список
    agg_dict = {col: "first" for col in ["track_name", "artists", "album_name", "popularity"] + AUDIO_FEATURE_COLS}
    agg_dict["track_genre"] = lambda s: sorted(set(s.tolist()))
    df_dedup = df.groupby("track_id", as_index=False).agg(agg_dict)
    df_dedup = df_dedup.rename(columns={"track_genre": "genres_list"})
    df_dedup["primary_genre"] = df_dedup["genres_list"].apply(lambda g: g[0])

    # Стратифицированное сэмплирование по основному жанру
    per_genre = max(1, num_audios // len(target_genres))
    sampled_parts = []
    used_ids = set()

    for genre in sorted(target_genres):
        sub = df_dedup[df_dedup["primary_genre"] == genre]
        n_take = min(len(sub), per_genre)
        if n_take > 0:
            part = sub.sample(n=n_take, random_state=seed)
            sampled_parts.append(part)
            used_ids.update(part["track_id"].tolist())

    df_sampled = pd.concat(sampled_parts, ignore_index=True)

    # Если в редких жанрах (например, rock/metal) оказалось мало инструментала, добираем из оставшихся
    if len(df_sampled) < num_audios:
        remaining = df_dedup[~df_dedup["track_id"].isin(used_ids)]
        need = min(num_audios - len(df_sampled), len(remaining))
        if need > 0:
            extra = remaining.sample(n=need, random_state=seed)
            df_sampled = pd.concat([df_sampled, extra], ignore_index=True)

    df_sampled = df_sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df_sampled["audio_id"] = np.arange(len(df_sampled))

    genre_counts = df_sampled["primary_genre"].value_counts().to_dict()
    print(f"[Data] Подготовлено инструментальных треков: {len(df_sampled)}")
    print(f"[Data] Распределение по жанрам: {genre_counts}")
    return df_sampled


def load_all_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Удобная обёртка для загрузки обоих модальностей."""
    texts_df = load_literary_texts()
    audios_df = load_instrumental_tracks()
    return texts_df, audios_df