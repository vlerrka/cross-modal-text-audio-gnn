from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import pipeline

from configs.config import CFG, EMOTIONS, GENRES, RESULTS_DIR
from src.models.hetero_gnn import HeteroCrossModalGNN


class SoundtrackRecommender:
    """
    Индуктивный рекомендатель саундтрека для произвольного нового текста.
    Подключает новый текстовый узел к графу через эмоциональные и жанровые хабы
    (без исторических связей matches) и ранжирует инструментальные треки.
    """

    def __init__(self, device: Optional[str] = None):
        self.device = torch.device(device or CFG.device)

        ckpt_path = RESULTS_DIR / "checkpoints" / "hetero_gnn_full.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Чекпоинт не найден: {ckpt_path}. Сначала запусти: python3 scripts/run_experiments.py"
            )
        if not CFG.graph_path.exists():
            raise FileNotFoundError(
                f"Граф не найден: {CFG.graph_path}. Сначала запусти: python3 scripts/run_build_graph.py"
            )

        self.graph = torch.load(CFG.graph_path, weights_only=False)
        self.audios_df = pd.read_csv(CFG.audios_meta_path)

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model = HeteroCrossModalGNN(
            node_in_dims=ckpt["node_in_dims"],
            edge_types=ckpt["edge_types"],
            hidden_dim=CFG.hidden_dim,
            num_layers=CFG.num_gnn_layers,
            num_heads=CFG.num_heads,
            dropout=CFG.dropout,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.emotion_names = list(EMOTIONS.keys())
        self.emotion_nli_labels = [EMOTIONS[k][2] for k in self.emotion_names]
        self.emotion_va_matrix = np.array(
            [[EMOTIONS[k][0], EMOTIONS[k][1]] for k in self.emotion_names],
            dtype=np.float32,
        )

        self.genre_names = list(GENRES.keys())
        self.genre_nli_labels = [GENRES[k] for k in self.genre_names]

        print(f"[Recommender] Загрузка текстовых моделей ({CFG.text_encoder_name} и NLI)...")
        self.text_encoder = SentenceTransformer(CFG.text_encoder_name, device=str(self.device))

        # Для единичного текста NLI на CPU стабильно работает за ~1-2 сек без проблем MPS
        nli_device = 0 if str(self.device) == "cuda" else -1
        self.nli = pipeline(
            "zero-shot-classification",
            model=CFG.nli_model_name,
            device=nli_device,
        )
        print("[Recommender] Готов к работе.")

    def _classify_text(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        emo_res = self.nli(
            text,
            candidate_labels=self.emotion_nli_labels,
            hypothesis_template="The emotional tone and atmosphere of this story is {}.",
            multi_label=False,
        )
        emo_map = {lbl: float(score) for lbl, score in zip(emo_res["labels"], emo_res["scores"])}
        emo_probs = np.array([emo_map[lbl] for lbl in self.emotion_nli_labels], dtype=np.float32)
        emo_probs /= emo_probs.sum() + 1e-8

        gen_res = self.nli(
            text,
            candidate_labels=self.genre_nli_labels,
            hypothesis_template="This scene would best fit a soundtrack of {}.",
            multi_label=False,
        )
        gen_map = {lbl: float(score) for lbl, score in zip(gen_res["labels"], gen_res["scores"])}
        gen_probs = np.array([gen_map[lbl] for lbl in self.genre_nli_labels], dtype=np.float32)
        gen_probs /= gen_probs.sum() + 1e-8

        return emo_probs, gen_probs

    @torch.no_grad()
    def recommend(self, new_text: str, top_k: int = 5) -> Dict[str, object]:
        """Подбирает top_k инструментальных треков для нового текстового фрагмента."""
        cleaned = " ".join(str(new_text).split()).strip()
        if not cleaned:
            raise ValueError("Передан пустой текст.")

        excerpt = cleaned[: CFG.max_text_chars]

        # 1. Признаки нового текста (384D + NLI-вероятности эмоций и жанров)
        x_new = self.text_encoder.encode(
            [excerpt],
            normalize_embeddings=True,
            convert_to_tensor=True,
        ).detach().cpu().float()

        emo_probs, gen_probs = self._classify_text(excerpt)
        text_va = emo_probs @ self.emotion_va_matrix

        top_emo_idxs = np.argsort(-emo_probs)[: CFG.top_k_text_emotions]
        top_gen_idxs = np.argsort(-gen_probs)[: CFG.top_k_text_genres]

        top_emotion = self.emotion_names[int(top_emo_idxs[0])]
        top_genres = [self.genre_names[int(i)] for i in top_gen_idxs]

        # 2. Добавляем новый узел в копию словарей признаков и рёбер (без связей matches)
        new_tid = self.graph["text"].num_nodes
        x_dict_aug = {
            ntype: self.graph[ntype].x.clone() for ntype in self.graph.node_types
        }
        x_dict_aug["text"] = torch.cat([x_dict_aug["text"], x_new], dim=0)

        edge_dict_aug = {
            etype: self.graph[etype].edge_index.clone() for etype in self.graph.edge_types
        }

        new_emo_edges = torch.tensor(
            [[new_tid] * len(top_emo_idxs), [int(i) for i in top_emo_idxs]],
            dtype=torch.long,
        )
        edge_dict_aug[("text", "expresses", "emotion")] = torch.cat(
            [edge_dict_aug[("text", "expresses", "emotion")], new_emo_edges], dim=1
        )
        edge_dict_aug[("emotion", "rev_expresses", "text")] = torch.cat(
            [edge_dict_aug[("emotion", "rev_expresses", "text")], new_emo_edges.flip(0)], dim=1
        )

        new_gen_edges = torch.tensor(
            [[new_tid] * len(top_gen_idxs), [int(i) for i in top_gen_idxs]],
            dtype=torch.long,
        )
        edge_dict_aug[("text", "fits_genre", "genre")] = torch.cat(
            [edge_dict_aug[("text", "fits_genre", "genre")], new_gen_edges], dim=1
        )
        edge_dict_aug[("genre", "rev_fits_genre", "text")] = torch.cat(
            [edge_dict_aug[("genre", "rev_fits_genre", "text")], new_gen_edges.flip(0)], dim=1
        )

        # 3. Прогон через граф и ранжирование всех аудио-кандидатов
        x_dev = {k: v.to(self.device) for k, v in x_dict_aug.items()}
        e_dev = {k: v.to(self.device) for k, v in edge_dict_aug.items()}

        z_dict = self.model.encode(x_dev, e_dev)
        z_new = z_dict["text"][new_tid : new_tid + 1]
        z_audio = z_dict["audio"]

        scores = self.model.similarity_matrix(z_new, z_audio).squeeze(0).cpu()
        top_vals, top_idxs = torch.topk(scores, k=min(top_k, len(self.audios_df)))

        recommendations: List[Dict[str, object]] = []
        t_genres_set = set(top_genres)

        for rank, (aid, sim) in enumerate(zip(top_idxs.tolist(), top_vals.tolist()), start=1):
            row = self.audios_df.iloc[aid]
            a_genres = set(str(row["genres_str"]).split(","))
            shared_genres = sorted(t_genres_set.intersection(a_genres))
            shared_emo = (top_emotion == row["top_emotion"])

            path_parts = []
            if shared_emo:
                path_parts.append(f"узел emotion='{top_emotion}'")
            if shared_genres:
                path_parts.append(f"узел genre={shared_genres}")
            if not path_parts:
                path_parts.append("2-слойный Message Passing в VA-пространстве")

            track_id = str(row["track_id"])
            recommendations.append(
                {
                    "rank": rank,
                    "track_name": str(row["track_name"]),
                    "artists": str(row["artists"]),
                    "genres": str(row["genres_str"]),
                    "emotion": str(row["top_emotion"]),
                    "valence": float(row["valence"]),
                    "energy": float(row["energy"]),
                    "tempo": float(row["tempo"]),
                    "cos_sim": float(sim),
                    "graph_path": " + ".join(path_parts),
                    "spotify_url": f"https://open.spotify.com/track/{track_id}",
                }
            )

        return {
            "text_emotion": top_emotion,
            "text_genres": top_genres,
            "text_va": (float(text_va[0]), float(text_va[1])),
            "emotion_probs": {
                name: float(p) for name, p in zip(self.emotion_names, emo_probs)
            },
            "recommendations": recommendations,
        }


_DEFAULT_RECOMMENDER: Optional[SoundtrackRecommender] = None


def recommend(new_text: str, top_k: int = 5) -> Dict[str, object]:
    """Удобная функция-обёртка: лениво загружает модель 1 раз и подбирает треки."""
    global _DEFAULT_RECOMMENDER
    if _DEFAULT_RECOMMENDER is None:
        _DEFAULT_RECOMMENDER = SoundtrackRecommender()
    return _DEFAULT_RECOMMENDER.recommend(new_text=new_text, top_k=top_k)