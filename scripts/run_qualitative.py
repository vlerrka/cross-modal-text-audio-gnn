import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))

from configs.config import CFG, RESULTS_DIR
from src.models.hetero_gnn import HeteroCrossModalGNN


def _is_clean_story(text: str) -> bool:
    """Отсекает читательские комментарии из writingprompts, оставляя художественные сцены."""
    head = str(text)[:260].lower()
    comment_markers = (
        "fantastic read",
        "great read",
        "enjoyed how you",
        "really enjoyed",
        "loved this story",
        "great story",
        "thank you for writing",
    )
    return not any(marker in head for marker in comment_markers)


def main():
    ckpt_path = RESULTS_DIR / "checkpoints" / "hetero_gnn_full.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            "Чекпоинт модели не найден. Сначала запусти: python scripts/run_experiments.py"
        )

    device = torch.device(CFG.device)
    graph = torch.load(CFG.graph_path, weights_only=False)
    texts_df = pd.read_csv(CFG.texts_meta_path)
    audios_df = pd.read_csv(CFG.audios_meta_path)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = HeteroCrossModalGNN(
        node_in_dims=ckpt["node_in_dims"],
        edge_types=ckpt["edge_types"],
        hidden_dim=CFG.hidden_dim,
        num_layers=CFG.num_gnn_layers,
        num_heads=CFG.num_heads,
        dropout=CFG.dropout,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    g_dev = graph.to(device)
    with torch.no_grad():
        z_dict = model.encode(g_dev.x_dict, g_dev.edge_index_dict)
        sim_matrix = model.similarity_matrix(z_dict["text"], z_dict["audio"]).cpu()

    target_emotions = ["fearful", "sad", "epic"]
    selected_ids = []
    for emo in target_emotions:
        sub = texts_df[texts_df["top_emotion"] == emo]
        clean_sub = sub[sub["text"].apply(_is_clean_story)]
        if len(clean_sub) > 0:
            selected_ids.append(int(clean_sub.iloc[0]["text_id"]))
        elif len(sub) > 0:
            selected_ids.append(int(sub.iloc[0]["text_id"]))

    lines = []
    for tid in selected_ids:
        t_row = texts_df.iloc[tid]
        scores = sim_matrix[tid]
        top_audio_idxs = torch.topk(scores, k=3).indices.tolist()

        lines.append("=" * 80)
        lines.append(f"ТЕКСТ #{tid} | Эмоция: {t_row['top_emotion']} | Жанры: {t_row['top_genres']}")
        lines.append(
            f"VA текста: (Valence={t_row['va_valence']:.2f}, Arousal={t_row['va_arousal']:.2f})"
        )
        lines.append(f"Фрагмент: {t_row['text'][:380]}...")
        lines.append("\nТоп-3 рекомендованных саундтрека:")

        t_genres = set(str(t_row["top_genres"]).split(","))
        for rank, aid in enumerate(top_audio_idxs, start=1):
            a_row = audios_df.iloc[aid]
            a_genres = set(str(a_row["genres_str"]).split(","))
            shared_genres = t_genres.intersection(a_genres)
            shared_emo = t_row["top_emotion"] == a_row["top_emotion"]

            explain_parts = []
            if shared_emo:
                explain_parts.append(f"общий узел emotion='{t_row['top_emotion']}'")
            if shared_genres:
                explain_parts.append(f"общий узел genre={sorted(shared_genres)}")
            if not explain_parts:
                explain_parts.append("латентное сближение через 2-слойный Message Passing в VA-пространстве")

            lines.append(
                f"  {rank}. {a_row['artists']} — «{a_row['track_name']}» "
                f"(cos_sim={scores[aid]:.3f})"
            )
            lines.append(
                f"     Жанр: {a_row['genres_str']} | Эмоция: {a_row['top_emotion']} | "
                f"V={a_row['valence']:.2f}, E={a_row['energy']:.2f}, Tempo={a_row['tempo']:.0f} BPM"
            )
            lines.append(f"     Путь в графе: {' + '.join(explain_parts)}")

    report = "\n".join(lines)
    out_file = RESULTS_DIR / "qualitative_examples.txt"
    out_file.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n[Qualitative] Кейс-стади сохранены в: {out_file}")


if __name__ == "__main__":
    main()