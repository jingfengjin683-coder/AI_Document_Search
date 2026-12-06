from src.search import search
from src.semantic_search import semantic_search
from data.evaluation import evaluation_queries

def precision_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("k must be positive")
    top_k_ids = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    count = 0
    for document_id in top_k_ids:
        if document_id in relevant_set:
            count += 1
    return count / k

def reciprocal_rank(retrieved_ids, relevant_ids):
    relevant_set = set(relevant_ids)
    for rank, document_id in enumerate(retrieved_ids, start = 1):
        if (document_id in relevant_set):
            return 1 / rank
    return 0 

def mean_reciprocal_rank(rr_scores):
    if len(rr_scores) == 0:
        return 0.0
    return sum(rr_scores) / len(rr_scores)

def mean_precision_scores(precision_scores):
    if len (precision_scores) == 0:
        return 0.0
    return sum(precision_scores) / len(precision_scores)

def evaluate_search_engine(search_function, evaluation_queries, k=3):
    precision_scores = []
    rr_scores = []
    for item in evaluation_queries:
        query = item["query"]
        relevant_ids = item["relevant_ids"]
        results = search_function(query, top_k=k)
        retrieved_ids = [result["id"] for result in results]
        print(f"\nQuery: {query}")
        print(f"Relevant IDs: {relevant_ids}")
        print(f"Retrieved IDs: {retrieved_ids}")
        precision_score = precision_at_k(retrieved_ids, relevant_ids, k)
        rr_score = reciprocal_rank(retrieved_ids, relevant_ids)
        precision_scores.append(precision_score)
        rr_scores.append(rr_score)
    mps = mean_precision_scores(precision_scores)
    mrr = mean_reciprocal_rank(rr_scores)
    return mps, mrr

if __name__ == '__main__':
    print("Number of evaluation queries:", len(evaluation_queries))
    tfidf_results = evaluate_search_engine(search, evaluation_queries, k=3)
    semantic_results = evaluate_search_engine(semantic_search, evaluation_queries, k=3)
    print("TF_IDF", tfidf_results)
    print("Semantic Search:", semantic_results)