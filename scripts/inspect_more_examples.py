import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))

from configs.config import CFG, RESULTS_DIR
from src.models.hetero_gnn import HeteroCrossModalGNN


def _is_clean_story(text: str) -> bool:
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

    # Берём по 2 чистых рассказа на каждую из 6 эмоций
    selected_ids = []
    for emo in ["calm", "sad", "fearful", "epic", "joyful", "angry"]:
        sub = texts_df[texts_df["top_emotion"] == emo]
        clean_sub = sub[sub["text"].apply(_is_clean_story)]
        for _, row in clean_sub.head(2).iterrows():
            selected_ids.append(int(row["text_id"]))

    lines = []
    for tid in selected_ids:
        t_row = texts_df.iloc[tid]
        scores = sim_matrix[tid]
        top_audio_idxs = torch.topk(scores, k=3).indices.tolist()

        lines.append("=" * 80)
        lines.append(
            f"ТЕКСТ #{tid} | Эмоция: {t_row['top_emotion']} | Жанры: {t_row['top_genres']} | "
            f"VA=({t_row['va_valence']:.2f}, {t_row['va_arousal']:.2f})"
        )
        lines.append(f"Фрагмент: {t_row['text'][:340]}...")
        t_genres = set(str(t_row["top_genres"]).split(","))

        for rank, aid in enumerate(top_audio_idxs, start=1):
            a_row = audios_df.iloc[aid]
            a_genres = set(str(a_row["genres_str"]).split(","))
            shared_g = t_genres.intersection(a_genres)
            shared_e = t_row["top_emotion"] == a_row["top_emotion"]

            path = []
            if shared_e:
                path.append(f"emotion='{t_row['top_emotion']}'")
            if shared_g:
                path.append(f"genre={sorted(shared_g)}")
            if not path:
                path.append("2-слойный Message Passing (VA)")

            lines.append(
                f"  {rank}. {a_row['artists']} — «{a_row['track_name']}» "
                f"(cos={scores[aid]:.3f}, {a_row['genres_str']}, {a_row['top_emotion']}, "
                f"V={a_row['valence']:.2f}, E={a_row['energy']:.2f}, {a_row['tempo']:.0f} BPM) "
                f"[{' + '.join(path)}]"
            )

    out_text = "\n".join(lines)
    out_file = RESULTS_DIR / "more_qualitative_examples.txt"
    out_file.write_text(out_text, encoding="utf-8")
    print(out_text)
    print(f"\nСохранено в: {out_file}")


if __name__ == "__main__":
    main()