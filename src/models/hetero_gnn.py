import math
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATv2Conv

from configs.config import CFG


EdgeType = Tuple[str, str, str]


class HeteroCrossModalGNN(nn.Module):
    """
    Гетерогенная графовая нейросеть для кросс-модального сопоставления текста и аудио.

    Архитектура:
      1. Модальные линейные проекторы (Linear -> LayerNorm -> GELU -> Dropout)
         выравнивают разнородные признаки (384D, 9D, 2D, 10D) в общее пространство hidden_dim=128.
      2. Стек из L слоёв HeteroConv на базе многоголового динамического внимания GATv2Conv
         (heads=4, add_self_loops=False) с остаточными связями (Residual) и LayerNorm.
      3. Декодер предсказания связей (Link Prediction): масштабированное скалярное произведение.
    """

    def __init__(
        self,
        node_in_dims: Dict[str, int],
        edge_types: List[EdgeType],
        hidden_dim: int = CFG.hidden_dim,
        num_layers: int = CFG.num_gnn_layers,
        num_heads: int = CFG.num_heads,
        dropout: float = CFG.dropout,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) должен делиться на num_heads ({num_heads}) без остатка."
            )

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.head_dim = hidden_dim // num_heads

        # 1. Входные проекторы для каждого типа узлов
        self.input_proj = nn.ModuleDict()
        for ntype, in_dim in node_in_dims.items():
            self.input_proj[ntype] = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        # 2. Слои гетерогенной графовой свёртки с GATv2Conv
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            conv_dict = {}
            for etype in edge_types:
                # Для двудольных рёбер в PyG обязательно add_self_loops=False
                conv_dict[etype] = GATv2Conv(
                    in_channels=(hidden_dim, hidden_dim),
                    out_channels=self.head_dim,
                    heads=num_heads,
                    concat=True,
                    add_self_loops=False,
                    dropout=dropout,
                )
            self.convs.append(HeteroConv(conv_dict, aggr="sum"))

            layer_norms = nn.ModuleDict(
                {ntype: nn.LayerNorm(hidden_dim) for ntype in node_in_dims.keys()}
            )
            self.norms.append(layer_norms)

        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def encode(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Прямой проход (Message Passing), возвращающий скрытые представления узлов."""
        h = {
            ntype: self.input_proj[ntype](x)
            for ntype, x in x_dict.items()
            if ntype in self.input_proj
        }

        for conv, norm_dict in zip(self.convs, self.norms):
            # Фильтруем только те типы рёбер, которые реально присутствуют в текущем split
            active_edges = {
                etype: edge_index
                for etype, edge_index in edge_index_dict.items()
                if edge_index.numel() > 0
            }
            out_dict = conv(h, active_edges)

            h_next = {}
            for ntype, h_prev in h.items():
                if ntype in out_dict:
                    # Residual Connection + GELU + Dropout + LayerNorm
                    delta = self.drop(self.act(out_dict[ntype]))
                    h_next[ntype] = norm_dict[ntype](h_prev + delta)
                else:
                    # Если у типа узлов нет входящих сообщений (например, emotion/genre в Ablation)
                    h_next[ntype] = h_prev
            h = h_next

        return h

    def decode(
        self,
        z_text: torch.Tensor,
        z_audio: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Декодер предсказания связей: масштабированное скалярное произведение
        для заданных пар (text_idx, audio_idx). Возвращает логиты для BCEWithLogitsLoss.
        """
        src_idx, dst_idx = edge_label_index[0], edge_label_index[1]
        z_t = z_text[src_idx]
        z_a = z_audio[dst_idx]
        logits = (z_t * z_a).sum(dim=-1) / math.sqrt(self.hidden_dim)
        return logits

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        z_dict = self.encode(x_dict, edge_index_dict)
        return self.decode(z_dict["text"], z_dict["audio"], edge_label_index)

    @torch.no_grad()
    def similarity_matrix(
        self,
        z_text: torch.Tensor,
        z_audio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Вычисляет матрицу косинусного сходства [N_text, N_audio]
        для ранжирования кандидатов (расчёт MRR и Hits@K).
        """
        z_t = F.normalize(z_text, p=2, dim=-1)
        z_a = F.normalize(z_audio, p=2, dim=-1)
        return z_t @ z_a.T