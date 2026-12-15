from pathlib import Path
import argparse

from Pipelines.Sentence_Mining.Functions.corpus_pair_mining import(
    load_results,
    extract_corpus_pairs,
    deduplicate_pairs,
    export_results
)


# Config
parser = argparse.ArgumentParser(description="Run corpus-pair mining on Semantic Search Results.")
parser.add_argument("--input-path", type=Path, required=True, help="Incoming-only file")
parser.add_argument("--embedding-path", type=Path, required=True, help="Incoming Embeddings file")
parser.add_argument("--output-path", type=Path, help="Results output path")
args = parser.parse_args()


# INPUT_PATH = Path('/work/MatiasKokholmAppel#3073/RP_ACT/Pipelines/Sentence_Mining/Data/message_data_without_advisors.xlsx')
# EMBEDDING_PATH = Path('/work/RP_act/ACT/Data/embeddings/msg_lvl_WoA.npy')
# OUTPUT_PATH = Path('/work/MatiasKokholmAppel#3073/RP_ACT/Pipelines/Sentence_Mining/Results/Corpus_Mining/msg_WoA_corpus_pairs.xlsx')

def main():
    """
    Run corpus-pair mining on semantic search results.

    Load the semantic search results and corresponding corpus embeddings,
    extract corpus-corpus pairs with a positive similarity gain, and
    deduplicate the extracted pairs by retaining the highest-gain occurrence
    of each unique pair. Export the original extracted corpus-corpus pairs
    to the specified Excel workbook.
    """
    results_df, corpus_embeddings = load_results(
    results_path=args.input_path,
    embedding_path=args.embedding_path,
)

    corpus_pairs_df = extract_corpus_pairs(
        results_df=results_df,
        corpus_embeddings=corpus_embeddings,
    )

    corpus_pairs = deduplicate_pairs(
        corpus_pairs_df
    )

    export_results(
        output_path=args.output_path,
        corpus_pairs_df=corpus_pairs_df
    )
    
if __name__ == "__main__":
    main()