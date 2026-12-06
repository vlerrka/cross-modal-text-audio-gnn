import copy
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.data import HeteroData

from configs.config import CFG, RESULTS_DIR
from src.utils.seed import set_seed
from src.models.hetero_gnn import HeteroCrossModalGNN
from src.models.baselines import DualEncoderMLP, CLAPZeroShotBaseline
from src.evaluation.metrics import compute_roc_auc, compute_ranking_metrics


INFONCE_TAU = 0.08
TRAIN_EPOCHS = 250
TRAIN_PATIENCE = 30
TRAIN_LR = 2e-3


def _split_graph_links(graph: HeteroData) -> Tuple[HeteroData, HeteroData, HeteroData]:
    """Разделяет целевые связи ('text', 'matches', 'audio') на единые train / val / test."""
    set_seed(CFG.seed)
    transform = T.RandomLinkSplit(
        num_val=CFG.val_ratio,
        num_test=CFG.test_ratio,
        is_undirected=True,
        disjoint_train_ratio=0.5,
        neg_sampling_ratio=CFG.neg_sampling_ratio,
        add_negative_train_samples=True,
        edge_types=("text", "matches", "audio"),
        rev_edge_types=("audio", "rev_matches", "text"),
    )
    return transform(graph)


def _make_ablated_split(split_data: HeteroData) -> HeteroData:
    """Удаляет контекстные связи (emotion и genre) из готового сплита для Ablation Study."""
    g = copy.deepcopy(split_data)
    keep_edges = {("text", "matches", "audio"), ("audio", "rev_matches", "text")}
    for etype in list(g.edge_types):
        if etype not in keep_edges:
            del g[etype]
    return g


def _get_split_positives(
    train_data: HeteroData, val_data: HeteroData, test_data: HeteroData
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    edge_key = ("text", "matches", "audio")

    def _pos_from_labels(d: HeteroData) -> torch.Tensor:
        mask = d[edge_key].edge_label == 1
        return d[edge_key].edge_label_index[:, mask]

    train_sup_pos = _pos_from_labels(train_data)
    train_mp_pos = train_data[edge_key].edge_index
    train_all_pos = (
        torch.cat([train_mp_pos, train_sup_pos], dim=1)
        if train_mp_pos.numel() > 0
        else train_sup_pos
    )

    val_pos = _pos_from_labels(val_data)
    test_pos = _pos_from_labels(test_data)
    known_train_val = torch.cat([train_all_pos, val_pos], dim=1)
    return train_sup_pos, train_all_pos, val_pos, test_pos, known_train_val


def _compute_infonce_loss(
    z_text: torch.Tensor,
    z_audio: torch.Tensor,
    pos_edges: torch.Tensor,
    known_train_pos: torch.Tensor,
    tau: float = INFONCE_TAU,
) -> torch.Tensor:
    z_t = F.normalize(z_text, p=2, dim=-1)
    z_a = F.normalize(z_audio, p=2, dim=-1)
    sim_all = (z_t @ z_a.T) / tau

    t_idx = pos_edges[0]
    a_pos = pos_edges[1]
    logits = sim_all[t_idx]

    n_texts, n_audios = z_text.shape[0], z_audio.shape[0]
    known_mat = torch.zeros((n_texts, n_audios), dtype=torch.bool, device=z_text.device)
    if known_train_pos.numel() > 0:
        known_mat[known_train_pos[0], known_train_pos[1]] = True

    row_mask = known_mat[t_idx].clone()
    row_indices = torch.arange(t_idx.shape[0], device=z_text.device)
    row_mask[row_indices, a_pos] = False

    logits = logits.masked_fill(row_mask, -1e9)
    return F.cross_entropy(logits, a_pos)


def _cosine_pair_logits(
    z_text: torch.Tensor,
    z_audio: torch.Tensor,
    edge_label_index: torch.Tensor,
    tau: float = INFONCE_TAU,
) -> torch.Tensor:
    z_t = F.normalize(z_text, p=2, dim=-1)
    z_a = F.normalize(z_audio, p=2, dim=-1)
    src, dst = edge_label_index[0], edge_label_index[1]
    return (z_t[src] * z_a[dst]).sum(dim=-1) / tau


def train_and_eval_gnn(
    splits: Tuple[HeteroData, HeteroData, HeteroData],
    model_tag: str,
    save_checkpoint_path: Optional[str] = None,
) -> Dict[str, object]:
    set_seed(CFG.seed)
    device = torch.device(CFG.device)
    train_data, val_data, test_data = splits
    edge_key = ("text", "matches", "audio")

    train_sup_pos, train_all_pos, val_pos, test_pos, known_train_val = _get_split_positives(
        train_data, val_data, test_data
    )

    node_in_dims = {ntype: train_data[ntype].x.shape[1] for ntype in train_data.node_types}
    edge_types = list(train_data.edge_types)

    model = HeteroCrossModalGNN(
        node_in_dims=node_in_dims,
        edge_types=edge_types,
        hidden_dim=CFG.hidden_dim,
        num_layers=CFG.num_gnn_layers,
        num_heads=CFG.num_heads,
        dropout=CFG.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=TRAIN_LR, weight_decay=CFG.weight_decay
    )

    train_d = train_data.to(device)
    val_d = val_data.to(device)
    test_d = test_data.to(device)
    train_sup_dev = train_sup_pos.to(device)
    train_all_dev = train_all_pos.to(device)

    best_val_mrr = -1.0
    best_val_auc = 0.0
    best_state = None
    no_improve = 0
    stopped_epoch = TRAIN_EPOCHS
    history = {"train_loss": [], "val_auc": [], "val_mrr": []}

    for epoch in range(1, TRAIN_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        z_dict = model.encode(train_d.x_dict, train_d.edge_index_dict)
        loss = _compute_infonce_loss(
            z_dict["text"], z_dict["audio"], train_sup_dev, train_all_dev
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            vz_dict = model.encode(val_d.x_dict, val_d.edge_index_dict)
            val_logits = _cosine_pair_logits(
                vz_dict["text"], vz_dict["audio"], val_d[edge_key].edge_label_index
            )
            val_auc = compute_roc_auc(val_logits, val_d[edge_key].edge_label)
            val_sim = model.similarity_matrix(vz_dict["text"], vz_dict["audio"])
            val_mrr = compute_ranking_metrics(
                val_sim, val_pos, known_pos_edge_index=train_all_pos, ks=(1, 5, 10)
            )["MRR"]

        history["train_loss"].append(float(loss.item()))
        history["val_auc"].append(val_auc)
        history["val_mrr"].append(val_mrr)

        if val_mrr > best_val_mrr:
            best_val_mrr = val_mrr
            best_val_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= TRAIN_PATIENCE:
                stopped_epoch = epoch
                break

    model.load_state_dict(best_state)
    if save_checkpoint_path is not None:
        torch.save(
            {
                "state_dict": best_state,
                "node_in_dims": node_in_dims,
                "edge_types": edge_types,
            },
            save_checkpoint_path,
        )

    model.eval()
    with torch.no_grad():
        tz_dict = model.encode(test_d.x_dict, test_d.edge_index_dict)
        test_logits = _cosine_pair_logits(
            tz_dict["text"], tz_dict["audio"], test_d[edge_key].edge_label_index
        )
        test_auc = compute_roc_auc(test_logits, test_d[edge_key].edge_label)
        sim_matrix = model.similarity_matrix(tz_dict["text"], tz_dict["audio"])

    ranking = compute_ranking_metrics(
        sim_matrix=sim_matrix,
        pos_edge_index=test_pos,
        known_pos_edge_index=known_train_val,
    )

    result = {
        "model": model_tag,
        "ROC-AUC": test_auc,
        "Val-AUC": best_val_auc,
        "stopped_epoch": stopped_epoch,
        **ranking,
        "history": history,
    }
    print(
        f"[{model_tag}] ROC-AUC={test_auc:.4f} | MRR={ranking['MRR']:.4f} | "
        f"Hits@1={ranking['Hits@1']:.4f} | Hits@5={ranking['Hits@5']:.4f} | "
        f"Hits@10={ranking['Hits@10']:.4f} (ep={stopped_epoch})"
    )
    return result


def train_and_eval_mlp(
    splits: Tuple[HeteroData, HeteroData, HeteroData],
) -> Dict[str, object]:
    set_seed(CFG.seed)
    device = torch.device(CFG.device)
    train_data, val_data, test_data = splits
    edge_key = ("text", "matches", "audio")

    _, train_all_pos, val_pos, test_pos, known_train_val = _get_split_positives(
        train_data, val_data, test_data
    )

    model = DualEncoderMLP(
        text_in_dim=train_data["text"].x.shape[1],
        audio_in_dim=train_data["audio"].x.shape[1],
        hidden_dim=CFG.hidden_dim,
        dropout=CFG.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=TRAIN_LR, weight_decay=CFG.weight_decay
    )

    x_t = train_data["text"].x.to(device)
    x_a = train_data["audio"].x.to(device)
    train_all_dev = train_all_pos.to(device)
    val_idx = val_data[edge_key].edge_label_index.to(device)
    val_lbl = val_data[edge_key].edge_label.to(device)
    test_idx = test_data[edge_key].edge_label_index.to(device)
    test_lbl = test_data[edge_key].edge_label.to(device)

    best_val_mrr = -1.0
    best_val_auc = 0.0
    best_state = None
    no_improve = 0
    stopped_epoch = TRAIN_EPOCHS
    history = {"train_loss": [], "val_auc": [], "val_mrr": []}

    for epoch in range(1, TRAIN_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        z_t, z_a = model.encode(x_t, x_a)
        loss = _compute_infonce_loss(z_t, z_a, train_all_dev, train_all_dev)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            vz_t, vz_a = model.encode(x_t, x_a)
            val_logits = _cosine_pair_logits(vz_t, vz_a, val_idx)
            val_auc = compute_roc_auc(val_logits, val_lbl)
            val_sim = model.similarity_matrix(vz_t, vz_a)
            val_mrr = compute_ranking_metrics(
                val_sim, val_pos, known_pos_edge_index=train_all_pos, ks=(1, 5, 10)
            )["MRR"]

        history["train_loss"].append(float(loss.item()))
        history["val_auc"].append(val_auc)
        history["val_mrr"].append(val_mrr)

        if val_mrr > best_val_mrr:
            best_val_mrr = val_mrr
            best_val_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= TRAIN_PATIENCE:
                stopped_epoch = epoch
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tz_t, tz_a = model.encode(x_t, x_a)
        test_logits = _cosine_pair_logits(tz_t, tz_a, test_idx)
        test_auc = compute_roc_auc(test_logits, test_lbl)
        sim_matrix = model.similarity_matrix(tz_t, tz_a)

    ranking = compute_ranking_metrics(
        sim_matrix=sim_matrix,
        pos_edge_index=test_pos,
        known_pos_edge_index=known_train_val,
    )

    result = {
        "model": "Dual-Encoder MLP",
        "ROC-AUC": test_auc,
        "Val-AUC": best_val_auc,
        "stopped_epoch": stopped_epoch,
        **ranking,
        "history": history,
    }
    print(
        f"[Dual-Encoder MLP] ROC-AUC={test_auc:.4f} | MRR={ranking['MRR']:.4f} | "
        f"Hits@1={ranking['Hits@1']:.4f} | Hits@5={ranking['Hits@5']:.4f} | "
        f"Hits@10={ranking['Hits@10']:.4f} (ep={stopped_epoch})"
    )
    return result


def eval_clap_baseline(
    splits: Tuple[HeteroData, HeteroData, HeteroData],
    texts_df: pd.DataFrame,
    audios_df: pd.DataFrame,
) -> Dict[str, object]:
    train_data, val_data, test_data = splits
    edge_key = ("text", "matches", "audio")
    _, _, _, test_pos, known_train_val = _get_split_positives(
        train_data, val_data, test_data
    )

    clap = CLAPZeroShotBaseline(device=CFG.device)
    sim_matrix = clap.compute_similarity_matrix(texts_df, audios_df)

    test_label_index = test_data[edge_key].edge_label_index
    test_labels = test_data[edge_key].edge_label
    pair_scores = sim_matrix[test_label_index[0], test_label_index[1]] / INFONCE_TAU
    test_auc = compute_roc_auc(pair_scores, test_labels)

    ranking = compute_ranking_metrics(
        sim_matrix=sim_matrix,
        pos_edge_index=test_pos,
        known_pos_edge_index=known_train_val,
    )
    result = {
        "model": "CLAP (Zero-Shot)",
        "ROC-AUC": test_auc,
        "Val-AUC": test_auc,
        "stopped_epoch": 0,
        **ranking,
        "history": None,
    }
    print(
        f"[CLAP (Zero-Shot)] ROC-AUC={test_auc:.4f} | MRR={ranking['MRR']:.4f} | "
        f"Hits@1={ranking['Hits@1']:.4f} | Hits@5={ranking['Hits@5']:.4f} | Hits@10={ranking['Hits@10']:.4f}"
    )
    return result


def run_full_benchmark(
    graph: HeteroData,
    texts_df: pd.DataFrame,
    audios_df: pd.DataFrame,
    run_clap: bool = True,
) -> List[Dict[str, object]]:
    ckpt_dir = RESULTS_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    splits = _split_graph_links(graph)
    ablated_splits = tuple(_make_ablated_split(s) for s in splits)

    results = []
    if run_clap:
        results.append(eval_clap_baseline(splits, texts_df, audios_df))

    results.append(train_and_eval_mlp(splits))
    results.append(train_and_eval_gnn(ablated_splits, model_tag="GNN (Ablation)"))
    results.append(
        train_and_eval_gnn(
            splits,
            model_tag="Hetero-GNN (Full)",
            save_checkpoint_path=str(ckpt_dir / "hetero_gnn_full.pt"),
        )
    )
    return results


def run_cold_start_benchmark(
    graph: HeteroData,
    cold_ratio: float = 0.15,
) -> List[Dict[str, object]]:
    set_seed(CFG.seed)
    device = torch.device(CFG.device)
    n_texts = graph["text"].num_nodes
    rng = np.random.default_rng(CFG.seed)
    perm_nodes = rng.permutation(n_texts)
    n_cold = max(1, int(n_texts * cold_ratio))
    cold_ids = set(perm_nodes[:n_cold].tolist())

    cold_mask = torch.zeros(n_texts, dtype=torch.bool)
    for tid in cold_ids:
        cold_mask[tid] = True

    edge_key = ("text", "matches", "audio")
    rev_key = ("audio", "rev_matches", "text")

    all_matches = graph[edge_key].edge_index
    is_cold_edge = cold_mask[all_matches[0]]

    warm_edges = all_matches[:, ~is_cold_edge]
    cold_pos_edges = all_matches[:, is_cold_edge]

    n_warm = warm_edges.shape[1]
    perm = torch.randperm(n_warm)
    n_val = max(1, int(0.15 * n_warm))
    val_pos = warm_edges[:, perm[:n_val]]
    train_all_warm = warm_edges[:, perm[n_val:]]

    n_train = train_all_warm.shape[1]
    perm_t = torch.randperm(n_train)
    n_mp = n_train // 2
    train_mp = train_all_warm[:, perm_t[:n_mp]]
    train_sup = train_all_warm[:, perm_t[n_mp:]]

    mp_graph_full = copy.deepcopy(graph)
    mp_graph_full[edge_key].edge_index = train_mp
    mp_graph_full[rev_key].edge_index = torch.stack([train_mp[1], train_mp[0]], dim=0)

    cold_results = []

    # 1. Dual-Encoder MLP на Cold Start
    set_seed(CFG.seed)
    mlp = DualEncoderMLP(
        text_in_dim=graph["text"].x.shape[1],
        audio_in_dim=graph["audio"].x.shape[1],
        hidden_dim=CFG.hidden_dim,
        dropout=CFG.dropout,
    ).to(device)
    opt_mlp = torch.optim.AdamW(mlp.parameters(), lr=TRAIN_LR, weight_decay=CFG.weight_decay)
    x_t = graph["text"].x.to(device)
    x_a = graph["audio"].x.to(device)
    train_warm_dev = train_all_warm.to(device)

    best_mrr, best_state, no_imp = -1.0, None, 0
    for _ in range(TRAIN_EPOCHS):
        mlp.train()
        opt_mlp.zero_grad()
        zt, za = mlp.encode(x_t, x_a)
        loss = _compute_infonce_loss(zt, za, train_warm_dev, train_warm_dev)
        loss.backward()
        opt_mlp.step()

        mlp.eval()
        with torch.no_grad():
            vzt, vza = mlp.encode(x_t, x_a)
            vsim = mlp.similarity_matrix(vzt, vza)
            vmrr = compute_ranking_metrics(
                vsim, val_pos, known_pos_edge_index=train_all_warm, ks=(1, 5, 10)
            )["MRR"]
        if vmrr > best_mrr:
            best_mrr, best_state, no_imp = vmrr, copy.deepcopy(mlp.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= TRAIN_PATIENCE:
                break

    mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        zt, za = mlp.encode(x_t, x_a)
        sim_mlp = mlp.similarity_matrix(zt, za)
    r_mlp = compute_ranking_metrics(sim_mlp, cold_pos_edges)
    cold_results.append({"model": "Dual-Encoder MLP (Cold)", **r_mlp})
    print(
        f"[Dual-Encoder MLP (Cold)] MRR={r_mlp['MRR']:.4f} | Hits@1={r_mlp['Hits@1']:.4f} | "
        f"Hits@5={r_mlp['Hits@5']:.4f} | Hits@10={r_mlp['Hits@10']:.4f}"
    )

    # 2. GNN (Ablation) и Hetero-GNN (Full) на Cold Start
    train_sup_dev = train_sup.to(device)
    train_all_warm_dev = train_all_warm.to(device)

    for tag, g_variant in [
        ("GNN Ablation (Cold)", _make_ablated_split(mp_graph_full)),
        ("Hetero-GNN Full (Cold)", mp_graph_full),
    ]:
        set_seed(CFG.seed)
        g_dev = g_variant.to(device)
        node_in_dims = {nt: g_variant[nt].x.shape[1] for nt in g_variant.node_types}
        gnn = HeteroCrossModalGNN(
            node_in_dims=node_in_dims,
            edge_types=list(g_variant.edge_types),
            hidden_dim=CFG.hidden_dim,
            num_layers=CFG.num_gnn_layers,
            num_heads=CFG.num_heads,
            dropout=CFG.dropout,
        ).to(device)
        opt_gnn = torch.optim.AdamW(
            gnn.parameters(), lr=TRAIN_LR, weight_decay=CFG.weight_decay
        )

        best_mrr, best_state, no_imp = -1.0, None, 0
        for _ in range(TRAIN_EPOCHS):
            gnn.train()
            opt_gnn.zero_grad()
            zd = gnn.encode(g_dev.x_dict, g_dev.edge_index_dict)
            loss = _compute_infonce_loss(zd["text"], zd["audio"], train_sup_dev, train_all_warm_dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gnn.parameters(), max_norm=2.0)
            opt_gnn.step()

            gnn.eval()
            with torch.no_grad():
                vzd = gnn.encode(g_dev.x_dict, g_dev.edge_index_dict)
                vsim = gnn.similarity_matrix(vzd["text"], vzd["audio"])
                vmrr = compute_ranking_metrics(
                    vsim, val_pos, known_pos_edge_index=train_all_warm, ks=(1, 5, 10)
                )["MRR"]
            if vmrr > best_mrr:
                best_mrr, best_state, no_imp = vmrr, copy.deepcopy(gnn.state_dict()), 0
            else:
                no_imp += 1
                if no_imp >= TRAIN_PATIENCE:
                    break

        gnn.load_state_dict(best_state)
        gnn.eval()
        with torch.no_grad():
            z_dict = gnn.encode(g_dev.x_dict, g_dev.edge_index_dict)
            sim_gnn = gnn.similarity_matrix(z_dict["text"], z_dict["audio"])

        r_gnn = compute_ranking_metrics(sim_gnn, cold_pos_edges)
        cold_results.append({"model": tag, **r_gnn})
        print(
            f"[{tag}] MRR={r_gnn['MRR']:.4f} | Hits@1={r_gnn['Hits@1']:.4f} | "
            f"Hits@5={r_gnn['Hits@5']:.4f} | Hits@10={r_gnn['Hits@10']:.4f}"
        )

    return cold_results