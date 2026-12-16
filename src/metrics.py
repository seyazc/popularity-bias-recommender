import numpy as np


def evaluate_recommendations(
    recommendations, eval_users, relevant,
    popularity, n_items, k=10
):
    precisions = []
    recalls = []
    ndcgs = []

    top_k = np.asarray(recommendations)[:, :k]
    discounts = np.log2(np.arange(2, k + 2))

    for u, recs in zip(eval_users, top_k):
        rel = relevant[u]
        hits = np.array([i in rel for i in recs])

        precisions.append(hits.sum() / k)
        recalls.append(hits.sum() / len(rel))

        dcg = np.sum(hits / discounts)
        idcg = np.sum(1 / discounts[:min(len(rel), k)])

        ndcgs.append(dcg / idcg)

    return {
        f"Precision@{k}": np.mean(precisions),
        f"Recall@{k}": np.mean(recalls),
        f"NDCG@{k}": np.mean(ndcgs),
        f"Catalog Coverage@{k}": len(np.unique(top_k)) / n_items,
        f"ARP@{k}": np.mean(np.asarray(popularity)[top_k])
    }