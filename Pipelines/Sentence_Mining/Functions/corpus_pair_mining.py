from pathlib import Path

import pandas as pd
import numpy as np


# ================================================================
# LOAD RESULTS AND EMBEDDINGS
# ================================================================

def load_results(results_path, embedding_path):

    results_df = pd.read_excel(
        results_path,
        sheet_name="validation",
    )

    corpus_embeddings = np.load(
        embedding_path,
        mmap_mode="r",
    )

    print("Corpus embeddings:", corpus_embeddings.shape)
    print("Candidate rows:", len(results_df))

    return results_df, corpus_embeddings


# ================================================================
# CALCULATE PAIRWISE SIMILARITIES
# ================================================================

def calculate_pairwise_scores(group, corpus_embeddings):

    corpus_ids = group["corpus_id"].to_numpy(dtype=int)

    embeddings = corpus_embeddings[corpus_ids]

    scores = embeddings @ embeddings.T

    return scores


# ================================================================
# EXTRACT CORPUS-CORPUS PAIRS
# ================================================================

def extract_corpus_pairs(results_df, corpus_embeddings):

    corpus_pairs = []

    for query_index, group in results_df.groupby("query_index"):

        group = (
            group
            .drop_duplicates(subset="corpus_id")
            .reset_index(drop=True)
        )

        corpus_ids = group["corpus_id"].to_numpy(dtype=int)

        scores = calculate_pairwise_scores(
            group,
            corpus_embeddings,
        )

        # Compare all unique pairs within the current query group.
        for i in range(len(group)):
            for j in range(i + 1, len(group)):

                row_i = group.iloc[i]
                row_j = group.iloc[j]

                pair_score = float(scores[i, j])

                query_score_i = float(row_i["similarity_score"])
                query_score_j = float(row_j["similarity_score"])

                similarity_gain = pair_score - max(
                    query_score_i,
                    query_score_j,
                )

                if similarity_gain > 0:

                    corpus_pairs.append({
                        "query_index": query_index,
                        "query_text": row_i["query_text"],

                        "corpus_id_1": corpus_ids[i],
                        "corpus_id_2": corpus_ids[j],

                        "source_row_1": row_i["source_row"],
                        "source_row_2": row_j["source_row"],

                        "sentence_1": row_i["corpus_text"],
                        "sentence_2": row_j["corpus_text"],

                        "similarity_score": pair_score,
                        "query_score_1": query_score_i,
                        "query_score_2": query_score_j,
                        "similarity_gain": similarity_gain,

                        "sampling_strategy_1":
                            row_i["sampling_strategy"],
                        "sampling_strategy_2":
                            row_j["sampling_strategy"],

                        "pair_origin": "corpus_corpus",

                        # Manual coding
                        "relevant": "",
                        "stance": "",
                        "include_final": "",
                        "coder_notes": "",
                    })

    corpus_pairs_df = pd.DataFrame(corpus_pairs)

    print("Extracted corpus-corpus pairs:", len(corpus_pairs_df))

    return corpus_pairs_df


# ================================================================
# DEDUPLICATE CORPUS PAIRS
# ================================================================

def deduplicate_pairs(corpus_pairs_df):

    if corpus_pairs_df.empty:
        return corpus_pairs_df

    df = corpus_pairs_df.copy()

    df["pair_id"] = [
        tuple(sorted((a, b)))
        for a, b in zip(
            df["corpus_id_1"],
            df["corpus_id_2"],
        )
    ]

    df = (
        df
        .sort_values("similarity_gain", ascending=False)
        .drop_duplicates(subset="pair_id")
        .drop(columns="pair_id")
        .reset_index(drop=True)
    )

    print("Unique corpus-corpus pairs:", len(df))

    return df


# ================================================================
# EXPORT RESULTS
# ================================================================

def export_results(output_path, corpus_pairs_df):

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(
        output_path,
        engine="openpyxl",
    ) as writer:

        corpus_pairs_df.to_excel(
            writer,
            sheet_name="corpus-corpus-matches",
            index=False,
        )

    print("Results exported to:", output_path)

# def _precision_at_k(
#     output_path: str,
#     group,
#     k=10,
# ):
#     top_k = group.sort_values("rank").head(k)

#     if len(top_k) != k or top_k["relevant"].isna().any():
#         return float("nan")

#     return top_k["relevant"].mean()

#     precision = (
#         results.groupby("query_id")
#         .apply(lambda g: precision_at_k(g, k=10))
#     )

#     print("Mean Precision@10:", precision.mean())

#     precision.to_excel(output_path)

#     return precision
