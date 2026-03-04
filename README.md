# Кластеризация эмбеддингов научных статей

В данной работе для кластеризации используется метод k‑средних, который объединяет в группы статьи, ориентируясь на сходство их векторных представлений; затем из каждой группы с помощью TF‑IDF извлекаются ключевые понятия.

## Как запустить:
```bash
git clone https://github.com/daniel-markin/Article-Embeddings-Clustering.git && cd Article-Embeddings-Clustering && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python main.py
```

## Результат работы программы:
![](clusters.png)