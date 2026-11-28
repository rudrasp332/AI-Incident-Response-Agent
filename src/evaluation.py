
def calculate_precision(retrieved, relevant):
    """
    Calculate how many retrieved documents
    are actually relevant.
    """

    if not retrieved:
        return 0.0

    relevant_retrieved = sum(
        1 for item in retrieved
        if item in relevant
    )

    return relevant_retrieved / len(retrieved)


def calculate_recall(retrieved, relevant):
    """
    Calculate how many relevant documents
    were successfully retrieved.
    """

    if not relevant:
        return 0.0

    relevant_retrieved = sum(
        1 for item in retrieved
        if item in relevant
    )

    return relevant_retrieved / len(relevant)


def calculate_f1(precision, recall):
    """
    Combine precision and recall into
    one evaluation score.
    """

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
    ) / (precision + recall)


def evaluate_retrieval(retrieved, relevant):
    """
    Calculate all retrieval metrics.
    """

    precision = calculate_precision(
        retrieved,
        relevant
    )

    recall = calculate_recall(
        retrieved,
        relevant
    )

    f1 = calculate_f1(
        precision,
        recall
    )

    return {
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1_score": round(f1, 2)
    }
