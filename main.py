import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import requests
import umap
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
import torch
from transformers import AutoTokenizer, AutoModel


def fetch_arXiv(query: str, max_results: int = 100) -> List[Tuple[str, str]]:
    base_url = "http://export.arxiv.org/api/query"
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }

    response = requests.get(base_url, params=params, timeout=30)
    response.raise_for_status()

    import xml.etree.ElementTree as ET
    root = ET.fromstring(response.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers = []
    for entry in root.findall("atom:entry", ns):
        title = entry.find("atom:title", ns).text.strip().replace("\n", " ")
        abstract = entry.find("atom:summary", ns).text.strip().replace("\n", " ")
        papers.append((title, abstract))
    return papers


def embed_texts(
    texts: List[str],
    model_name: str = "distilbert-base-uncased",
    batch_size: int = 32,
    device: str | None = None,
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    all_embeds = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)

            outputs = model(**encoded, output_hidden_states=False)
            token_emb = outputs.last_hidden_state          

            mask = encoded.attention_mask.unsqueeze(-1)    
            masked = token_emb * mask
            summed = masked.sum(dim=1)                
            counts = mask.sum(dim=1)                 
            batch_emb = summed / counts

            batch_emb = torch.nn.functional.normalize(batch_emb, p=2, dim=1)
            all_embeds.append(batch_emb.cpu().numpy())

    return np.vstack(all_embeds)


def reduce_dimensionality(
    embeddings: np.ndarray, n_components: int = 2, random_state: int = 42
) -> np.ndarray:
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=n_components,
        metric="cosine",
        random_state=random_state,
    )
    return reducer.fit_transform(embeddings)


def cluster_embeddings(
    embeddings: np.ndarray, n_clusters: int = 5, random_state: int = 42
) -> np.ndarray:
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init="auto",
    )
    return kmeans.fit_predict(embeddings)


def get_cluster_keywords(
    texts: List[str],
    labels: np.ndarray,
    top_n: int = 3,
) -> dict[int, str]:
    cluster_texts = defaultdict(list)
    for txt, lbl in zip(texts, labels):
        cluster_texts[lbl].append(txt)

    nltk.download("stopwords", quiet=True)
    stop_words = set(nltk.corpus.stopwords.words("english"))

    vectorizer = TfidfVectorizer(
        stop_words=list(stop_words),
        max_features=5000,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    vocab = np.array(vectorizer.get_feature_names_out())

    label_to_phrase = {}
    for lbl in cluster_texts.keys():
        idx = [i for i, _ in enumerate(texts) if labels[i] == lbl]

        mean_tfidf = tfidf_matrix[idx].mean(axis=0).A1
        top_terms = vocab[np.argsort(mean_tfidf)[-top_n:]][::-1]
        label_to_phrase[lbl] = " ".join(top_terms)

    return label_to_phrase


def plot_clusters(
    reduced: np.ndarray,
    numeric_labels: np.ndarray,
    textual_labels: dict[int, str],
    output_path: Path = Path("clusters.png"),
) -> None:
    plt.figure(figsize=(12, 8))

    scatter = plt.scatter(
        reduced[:, 0],
        reduced[:, 1],
        c=numeric_labels,
        cmap="tab10",
        s=40,
        alpha=0.7,
        edgecolor="k",
        linewidth=0.5,
    )

    plt.title("Кластеризация эмбеддингов научных статей")
    plt.xlabel("UMAP‑1")
    plt.ylabel("UMAP‑2")

    handles = []
    for cid in np.unique(numeric_labels):
        color = scatter.cmap(scatter.norm(cid))
        handles.append(
            plt.Line2D(
                [], [], marker="o", color=color, linestyle="", markersize=8,
                label=textual_labels[cid]
            )
        )
    plt.legend(handles=handles, title="Ключевые понятия", loc="best", fontsize="small")

    for i, (x, y) in enumerate(reduced[:10]):
        plt.text(x, y, f"{i}", fontsize=8, ha="right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--query",
        type=str,
        default="cat:cs.CL",
        help="категория arXiv",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=5000,
        help="Максимальное количество статей",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=8,
        help="Количество кластеров",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("clusters.png"),
        help="Путь для сохранения графика",
    )
    args = parser.parse_args()

    papers = fetch_arXiv(args.query, max_results=args.max_papers)
    titles, abstracts = zip(*papers)
    texts = [f"{t}. {a}" for t, a in zip(titles, abstracts)]

    embeddings = embed_texts(
        texts,
        model_name="distilbert-base-uncased",
        batch_size=32,
    )

    reduced = reduce_dimensionality(embeddings)

    numeric_labels = cluster_embeddings(embeddings, n_clusters=args.clusters)

    label_map = get_cluster_keywords(texts, numeric_labels, top_n=3)

    plot_clusters(
        reduced,
        numeric_labels,
        label_map,
        output_path=args.output,
    )

    mapping_path = Path("cluster_mapping.json")
    with mapping_path.open("w") as f:
        json.dump({int(k): v for k, v in label_map.items()}, f, indent=2)


if __name__ == "__main__":
    main()