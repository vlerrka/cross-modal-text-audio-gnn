from collections import defaultdict
from typing import Dict, Optional, Set, Tuple
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def compute_roc_auc(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Вычисляет ROC-AUC по предсказанным логитам и бинарным меткам связей."""
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    y_true = labels.detach().cpu().numpy()
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, probs))


@torch.no_grad()
def compute_ranking_metrics(
    sim_matrix: torch.Tensor,
    pos_edge_index: torch.Tensor,
    known_pos_edge_index: Optional[torch.Tensor] = None,
    ks: Tuple[int, ...] = (1, 5, 10),
) -> Dict[str, float]:
    """
    Вычисляет метрики ранжирования (MRR, Hits@1, Hits@5, Hits@10)
    по матрице сходства [N_text, N_audio] в фильтрованном режиме (Filtered Ranking).

    Args:
        sim_matrix: матрица косинусного сходства размером [N_text, N_audio].
        pos_edge_index: тестовые позитивные пары [2, N_pos].
        known_pos_edge_index: известные позитивы (train+val+test) для фильтрации.
        ks: значения K для расчёта Hits@K.
    """
    sim_cpu = sim_matrix.detach().cpu()

    # Собираем все известные позитивные треки для каждого текста (для Filtered Ranking)
    known_by_text: Dict[int, Set[int]] = defaultdict(set)
    if known_pos_edge_index is not None and known_pos_edge_index.numel() > 0:
        for t, a in zip(
            known_pos_edge_index[0].tolist(), known_pos_edge_index[1].tolist()
        ):
            known_by_text[t].add(a)

    for t, a in zip(pos_edge_index[0].tolist(), pos_edge_index[1].tolist()):
        known_by_text[t].add(a)

    reciprocal_ranks = []
    hits = {k: [] for k in ks}

    src_list = pos_edge_index[0].tolist()
    dst_list = pos_edge_index[1].tolist()

    for t_idx, a_true in zip(src_list, dst_list):
        scores = sim_cpu[t_idx].clone()

        # Маскируем другие известные позитивы этого текста, кроме оцениваемого a_true
        for a_known in known_by_text[t_idx]:
            if a_known != a_true:
                scores[a_known] = -1e9

        target_score = scores[a_true]
        # Ранг = 1 + количество кандидатов со строго большим сходством
        rank = 1 + int((scores > target_score).sum().item())

        reciprocal_ranks.append(1.0 / rank)
        for k in ks:
            hits[k].append(1.0 if rank <= k else 0.0)

    metrics = {"MRR": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0}
    for k in ks:
        metrics[f"Hits@{k}"] = float(np.mean(hits[k])) if hits[k] else 0.0

    return metrics