import math
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, ClapModel

from configs.config import CFG


class DualEncoderMLP(nn.Module):
    """
    Классический двухбашенный нейросетевой бейзлайн без графа (Dual-Encoder).
    Проецирует текстовые (384D) и акустические (9D) признаки независимо
    в общее латентное пространство hidden_dim=128 и обучается на тех же парах matches.
    """

    def __init__(
        self,
        text_in_dim: int,
        audio_in_dim: int,
        hidden_dim: int = CFG.hidden_dim,
        dropout: float = CFG.dropout,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.text_encoder = nn.Sequential(
            nn.Linear(text_in_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        self.audio_encoder = nn.Sequential(
            nn.Linear(audio_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def encode(
        self, x_text: torch.Tensor, x_audio: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.text_encoder(x_text), self.audio_encoder(x_audio)

    def decode(
        self,
        z_text: torch.Tensor,
        z_audio: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        src_idx, dst_idx = edge_label_index[0], edge_label_index[1]
        logits = (z_text[src_idx] * z_audio[dst_idx]).sum(dim=-1) / math.sqrt(self.hidden_dim)
        return logits

    def forward(
        self,
        x_text: torch.Tensor,
        x_audio: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        z_t, z_a = self.encode(x_text, x_audio)
        return self.decode(z_t, z_a, edge_label_index)

    @torch.no_grad()
    def similarity_matrix(
        self, z_text: torch.Tensor, z_audio: torch.Tensor
    ) -> torch.Tensor:
        z_t = F.normalize(z_text, p=2, dim=-1)
        z_a = F.normalize(z_audio, p=2, dim=-1)
        return z_t @ z_a.T


class CLAPZeroShotBaseline:
    """
    Zero-Shot бейзлайн на базе предобученной мультимодальной модели LAION-CLAP.
    Поскольку датасет Spotify содержит табличные акустические дескрипторы без сырых WAV,
    для каждого трека формируется структурированное текстовое описание его звучания,
    после чего тексты сцен и описания треков проецируются в общее пространство CLAP.
    """

    def __init__(
        self,
        model_name: str = CFG.clap_model_name,
        device: str = CFG.device,
    ):
        self.model_name = model_name
        self.device = device
        self.tokenizer = None
        self.model = None

    def _lazy_load(self) -> None:
        if self.model is None:
            print(f"[CLAP] Загрузка предобученной модели '{self.model_name}'...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = ClapModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()

    @staticmethod
    def build_track_caption(row: pd.Series) -> str:
        """Преобразует акустические характеристики Spotify в текстовый аудио-промпт для CLAP."""
        tempo = float(row.get("tempo", 100.0))
        if tempo < 85:
            tempo_desc = "slow tempo"
        elif tempo < 120:
            tempo_desc = "moderate tempo"
        else:
            tempo_desc = "fast energetic tempo"

        acousticness = float(row.get("acousticness", 0.5))
        timbre_desc = "acoustic organic instruments" if acousticness > 0.5 else "electronic synthesized textures"

        mood = str(row.get("top_emotion", "atmospheric"))
        genres = str(row.get("genres_str", row.get("primary_genre", "instrumental"))).replace(",", " and ")

        return (
            f"An instrumental {genres} soundtrack music track with a {mood} atmosphere, "
            f"{tempo_desc}, featuring {timbre_desc}."
        )

    @torch.no_grad()
    def encode_texts(self, texts: List[str], batch_size: int = 32, desc: str = "CLAP") -> torch.Tensor:
        self._lazy_load()
        all_embeds = []

        for start in tqdm(range(0, len(texts), batch_size), desc=desc):
            batch = texts[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)

            outputs = self.model.get_text_features(**inputs)
            # Защита от различий в возвращаемом типе между версиями transformers
            if isinstance(outputs, torch.Tensor):
                feats = outputs
            elif hasattr(outputs, "text_embeds") and outputs.text_embeds is not None:
                feats = outputs.text_embeds
            elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                feats = outputs.pooler_output
            else:
                feats = outputs[0]

            feats = F.normalize(feats.float(), p=2, dim=-1)
            all_embeds.append(feats.cpu())

        return torch.cat(all_embeds, dim=0)

    @torch.no_grad()
    def compute_similarity_matrix(
        self,
        texts_df: pd.DataFrame,
        audios_df: pd.DataFrame,
    ) -> torch.Tensor:
        """Возвращает матрицу косинусного сходства [N_text, N_audio] в пространстве CLAP."""
        story_prompts = [
            f"Soundtrack music fitting this literary scene: {t[:400]}"
            for t in texts_df["text"].tolist()
        ]
        track_captions = [
            self.build_track_caption(row) for _, row in audios_df.iterrows()
        ]

        z_text = self.encode_texts(story_prompts, desc="CLAP Texts")
        z_audio = self.encode_texts(track_captions, desc="CLAP Track Captions")
        return z_text @ z_audio.T