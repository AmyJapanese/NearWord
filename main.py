import json
import math
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim


MODEL_NAME = "all-MiniLM-L6-v2"
WORDS_FILE = Path("words.txt")
CACHE_DIR = Path("cache")
EMBEDDINGS_CACHE = CACHE_DIR / "embeddings.pt"
META_CACHE = CACHE_DIR / "meta.json"


def load_words(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError("words.txt がありません。先に単語リストを作ってください。")

    words = []
    seen = set()

    for line in path.read_text(encoding="utf-8").splitlines():
        word = line.strip().lower()

        if not word:
            continue

        if word.startswith("#"):
            continue

        if word in seen:
            continue

        seen.add(word)
        words.append(word)

    return words


def load_meta() -> dict | None:
    if not META_CACHE.exists():
        return None

    try:
        return json.loads(META_CACHE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def cache_is_valid(words: list[str]) -> bool:
    if not EMBEDDINGS_CACHE.exists():
        return False

    meta = load_meta()

    if meta is None:
        return False

    return (
        meta.get("model_name") == MODEL_NAME
        and meta.get("words") == words
    )


def load_or_create_embeddings(
    model: SentenceTransformer,
    words: list[str],
) -> torch.Tensor:
    CACHE_DIR.mkdir(exist_ok=True)

    if cache_is_valid(words):
        print("候補単語ベクトルのキャッシュを読み込みます。")
        return torch.load(EMBEDDINGS_CACHE)

    print("キャッシュがないか、words.txt またはモデル名が変更されています。")
    print("候補単語をベクトル化しています。初回は少し時間がかかります。")

    embeddings = model.encode(
        words,
        convert_to_tensor=True,
        show_progress_bar=True,
    )

    torch.save(embeddings, EMBEDDINGS_CACHE)

    META_CACHE.write_text(
        json.dumps(
            {
                "model_name": MODEL_NAME,
                "words": words,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("キャッシュを保存しました。")

    return embeddings


def make_log_score(rank: int, total: int) -> float:
    return -math.log(rank / total)


def make_heat_score(rank: int, total: int) -> int:
    if rank <= 1:
        return 100

    score = 100 * (1 - math.log(rank) / math.log(total))
    return max(0, min(100, round(score)))


def estimate_rank(similarity: float, sorted_similarities: list[float]) -> int:
    """
    類似度リストは高い順。
    similarity より高いものの数 + 1 が順位。
    """
    rank = 1

    for sim in sorted_similarities:
        if sim > similarity:
            rank += 1
        else:
            break

    return rank


def main():
    print("Semantic Pair Ranker")
    print("第1単語から見た第2単語の意味的な近さをランキング風に表示します。")
    print("終了するには Ctrl+C。")
    print()

    words = load_words(WORDS_FILE)
    total = len(words)

    print(f"単語リスト: {total}語")

    model = SentenceTransformer(MODEL_NAME)
    word_embeddings = load_or_create_embeddings(model, words)

    word_set = set(words)

    print("\n準備完了。")
    print("-" * 40)

    while True:
        base_word = input("第1単語: ").strip().lower()
        compare_word = input("第2単語: ").strip().lower()

        if not base_word or not compare_word:
            print("両方入力してね。")
            print("-" * 40)
            continue

        base_embedding = model.encode(base_word, convert_to_tensor=True)
        compare_embedding = model.encode(compare_word, convert_to_tensor=True)

        # 直接の類似度
        pair_similarity = cos_sim(base_embedding, compare_embedding).item()

        # 第1単語 vs 候補単語全部
        similarities = cos_sim(base_embedding, word_embeddings)[0]

        # 順位計算用に高い順で並べる
        sorted_similarities = sorted(
            [float(sim) for sim in similarities],
            reverse=True,
        )

        rank = estimate_rank(pair_similarity, sorted_similarities)

        log_score = make_log_score(rank, total)
        heat_score = make_heat_score(rank, total)

        print()
        print(f"{base_word} から見た {compare_word}")
        print(f"類似度: {pair_similarity:.4f}")

        if compare_word in word_set:
            print(f"順位: {rank} / {total}")
        else:
            print(f"仮順位: {rank} / {total}")
            print("注: 第2単語は候補リスト外なので、差し込み順位です。")

        print(f"Logスコア: {log_score:.3f}")
        print(f"温度スコア: {heat_score} / 100")

        if rank <= 10:
            print("判定: 灼熱。かなり近い。")
        elif rank <= 100:
            print("判定: かなり近い。")
        elif rank <= 1000:
            print("判定: 近い方向にいる。")
        else:
            print("判定: まだ遠い。")

        print("-" * 40)


if __name__ == "__main__":
    main()