from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
import torch_geometric.transforms as T

from configs.config import CFG, EMOTIONS, GENRES


def _build_silver_matches(
    text_va: np.ndarray,
    text_genre_probs: np.ndarray,
    audio_va: np.ndarray,
    audios_genres: List[List[str]],
    genre_to_idx: Dict[str, int],
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Формирует целевые парные связи text <-> audio (Silver Standard).
    Используется непрерывная матрица совместимости (VA-близость + жанровая вероятность),
    чтобы граф учился обобщать латентные признаки, а не просто замыкать дискретные треугольники.
    """
    # 1. Непрерывная VA-близость: exp(-||VA_t - VA_a|| / tau) -> [N_text, N_audio]
    va_diff = text_va[:, None, :] - audio_va[None, :, :]
    va_dist = np.linalg.norm(va_diff, axis=-1)
    va_sim = np.exp(-va_dist / 0.25)

    # 2. Непрерывная жанровая совместимость: max(P_gen(t)[g] для жанров g трека)
    n_texts = text_genre_probs.shape[0]
    n_audios = len(audios_genres)
    genre_sim = np.zeros((n_texts, n_audios), dtype=np.float32)

    for j, g_list in enumerate(audios_genres):
        idxs = [genre_to_idx[g] for g in g_list if g in genre_to_idx]
        if idxs:
            genre_sim[:, j] = text_genre_probs[:, idxs].max(axis=1)

    total_score = CFG.silver_va_weight * va_sim + CFG.silver_genre_weight * genre_sim

    src_list, dst_list = [], []
    k = CFG.silver_matches_per_text
    for i in range(n_texts):
        top_audio_idxs = np.argsort(-total_score[i])[:k]
        for j in top_audio_idxs:
            src_list.append(i)
            dst_list.append(int(j))

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    return edge_index, total_score


def build_hetero_graph(
    texts_df: pd.DataFrame,
    audios_df: pd.DataFrame,
    features: Dict[str, object],
    save_artifacts: bool = True,
) -> HeteroData:
    """
    Собирает гетерогенный граф HeteroData с 4 типами узлов:
      - text (384D)
      - audio (9D)
      - emotion (2D VA-координаты)
      - genre (10D One-Hot)
    и двунаправленными рёбрами через T.ToUndirected().
    """
    emotion_names = list(EMOTIONS.keys())
    genre_names = list(GENRES.keys())
    genre_to_idx = {g: i for i, g in enumerate(genre_names)}

    emotion_va = torch.tensor(
        [[EMOTIONS[e][0], EMOTIONS[e][1]] for e in emotion_names],
        dtype=torch.float32,
    )
    genre_x = torch.eye(len(genre_names), dtype=torch.float32)

    data = HeteroData()
    data["text"].x = features["x_text"]
    data["audio"].x = features["x_audio"]
    data["emotion"].x = emotion_va
    data["genre"].x = genre_x

    # Сохраняем непрерывные VA-координаты как атрибуты узлов (полезно для анализа и бейзлайнов)
    data["text"].va = torch.from_numpy(features["text_va"]).float()
    data["audio"].va = torch.from_numpy(features["audio_va"]).float()

    # 1. Ребра text -> emotion (top-k по NLI)
    text_emo_probs = features["text_emo_probs"]
    t_emo_src, t_emo_dst = [], []
    top_emotions_per_text = []
    for i, probs in enumerate(text_emo_probs):
        top_idxs = np.argsort(-probs)[: CFG.top_k_text_emotions]
        top_emotions_per_text.append(emotion_names[top_idxs[0]])
        for e_idx in top_idxs:
            t_emo_src.append(i)
            t_emo_dst.append(int(e_idx))
    data["text", "expresses", "emotion"].edge_index = torch.tensor(
        [t_emo_src, t_emo_dst], dtype=torch.long
    )

    # 2. Ребра text -> genre (top-k по NLI)
    text_genre_probs = features["text_genre_probs"]
    t_gen_src, t_gen_dst = [], []
    top_genres_per_text = []
    for i, probs in enumerate(text_genre_probs):
        top_idxs = np.argsort(-probs)[: CFG.top_k_text_genres]
        top_genres_per_text.append([genre_names[g] for g in top_idxs])
        for g_idx in top_idxs:
            t_gen_src.append(i)
            t_gen_dst.append(int(g_idx))
    data["text", "fits_genre", "genre"].edge_index = torch.tensor(
        [t_gen_src, t_gen_dst], dtype=torch.long
    )

    # 3. Ребра audio -> emotion (ближайшая эмоция в VA-пространстве)
    audio_va = features["audio_va"]
    emo_va_np = emotion_va.numpy()
    a_emo_src, a_emo_dst = [], []
    top_emotions_per_audio = []
    for j, va in enumerate(audio_va):
        dists = np.linalg.norm(emo_va_np - va[None, :], axis=1)
        top_idxs = np.argsort(dists)[: CFG.top_k_audio_emotions]
        top_emotions_per_audio.append(emotion_names[top_idxs[0]])
        for e_idx in top_idxs:
            a_emo_src.append(j)
            a_emo_dst.append(int(e_idx))
    data["audio", "conveys", "emotion"].edge_index = torch.tensor(
        [a_emo_src, a_emo_dst], dtype=torch.long
    )

    # 4. Ребра audio -> genre (из метаданных Spotify)
    audios_genres = audios_df["genres_list"].tolist()
    a_gen_src, a_gen_dst = [], []
    for j, g_list in enumerate(audios_genres):
        for g in g_list:
            if g in genre_to_idx:
                a_gen_src.append(j)
                a_gen_dst.append(genre_to_idx[g])
    data["audio", "belongs_to", "genre"].edge_index = torch.tensor(
        [a_gen_src, a_gen_dst], dtype=torch.long
    )

    # 5. Целевые ребра text -> audio (Silver Standard)
    matches_edge_index, _ = _build_silver_matches(
        text_va=features["text_va"],
        text_genre_probs=text_genre_probs,
        audio_va=audio_va,
        audios_genres=audios_genres,
        genre_to_idx=genre_to_idx,
    )
    data["text", "matches", "audio"].edge_index = matches_edge_index

    # Делаем все связи двунаправленными (добавляются rev_* типы рёбер для Message Passing)
    data = T.ToUndirected()(data)

    if save_artifacts:
        texts_meta = texts_df.copy()
        texts_meta["top_emotion"] = top_emotions_per_text
        texts_meta["top_genres"] = [",".join(gs) for gs in top_genres_per_text]
        texts_meta["va_valence"] = features["text_va"][:, 0]
        texts_meta["va_arousal"] = features["text_va"][:, 1]
        texts_meta.to_csv(CFG.texts_meta_path, index=False)

        audios_meta = audios_df.copy()
        audios_meta["top_emotion"] = top_emotions_per_audio
        audios_meta["genres_str"] = [",".join(gs) for gs in audios_genres]
        audios_meta.to_csv(CFG.audios_meta_path, index=False)

        torch.save(data, CFG.graph_path)
        print(f"[Graph] Граф сохранён: {CFG.graph_path}")
        print(f"[Graph] Метаданные сохранены: {CFG.texts_meta_path}, {CFG.audios_meta_path}")

    return data