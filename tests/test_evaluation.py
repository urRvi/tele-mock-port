from src.evaluation import evaluate_retrieval, mean_reciprocal_rank, ndcg_at_k, recall_at_k


def test_perfect_retrieval_metrics():
    rel = {0, 2}
    retrieved = [0, 2, 5, 1]
    k = 3
    m = evaluate_retrieval(rel, retrieved, k=k)
    assert m.recall_at_k == 1.0
    assert m.precision_at_k == 2 / 3
    assert m.hit_rate_at_k == 1.0
    assert m.mrr == 1.0
    assert m.ndcg_at_k > 0.99


def test_zero_when_irrelevant():
    rel = {9}
    retrieved = [0, 1, 2]
    m = evaluate_retrieval(rel, retrieved, k=3)
    assert m.hit_rate_at_k == 0.0
    assert m.mrr == 0.0


def test_mrr_second_rank():
    rel = {2}
    retrieved = [0, 2, 1]
    assert mean_reciprocal_rank(rel, retrieved) == 0.5


def test_recall_partial():
    rel = {0, 1, 2}
    retrieved = [0, 5, 5, 5]
    assert recall_at_k(rel, retrieved, k=4) == 1 / 3


def test_ndcg_bounded_with_duplicate_relevant_chunks():
    rel = {0}
    retrieved = [0, 0, 0, 1, 2]
    assert ndcg_at_k(rel, retrieved, k=5) <= 1.0 + 1e-9
