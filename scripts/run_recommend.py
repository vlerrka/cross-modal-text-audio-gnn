import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.models.recommender import SoundtrackRecommender


def _print_result(res: dict) -> None:
    v, a = res["text_va"]
    print("\n" + "=" * 75)
    print(f"Определённая эмоция текста : {res['text_emotion']} (Valence={v:.2f}, Arousal={a:.2f})")
    print(f"Подходящие жанры по NLI    : {', '.join(res['text_genres'])}")
    print("-" * 75)
    for item in res["recommendations"]:
        print(
            f"  {item['rank']}. {item['artists']} — «{item['track_name']}» "
            f"(cos_sim={item['cos_sim']:.3f})"
        )
        print(
            f"     Жанр: {item['genres']} | Эмоция: {item['emotion']} | "
            f"V={item['valence']:.2f}, E={item['energy']:.2f}, {item['tempo']:.0f} BPM"
        )
        print(f"     Путь в графе: {item['graph_path']}")
        print(f"     Послушать:    {item['spotify_url']}")
    print("=" * 75 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Подбор саундтрека к новому тексту")
    parser.add_argument("--text", type=str, default=None, help="Текст сцены (на английском)")
    parser.add_argument("--top-k", type=int, default=5, help="Сколько треков вывести")
    args = parser.parse_args()

    rec = SoundtrackRecommender()

    if args.text:
        res = rec.recommend(args.text, top_k=args.top_k)
        _print_result(res)
        return

    print("\nИнтерактивный режим (вставляй английский текст сцены; для выхода введи 'exit'):\n")
    while True:
        try:
            user_text = input("Текст сцены > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", "q"}:
            break

        res = rec.recommend(user_text, top_k=args.top_k)
        _print_result(res)


if __name__ == "__main__":
    main()