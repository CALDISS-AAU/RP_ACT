# ================================================================
# IMPORTS
# ================================================================

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from openpyxl.styles import Alignment
from sentence_transformers import SentenceTransformer, SimilarityFunction, util

logger = logging.getLogger(__name__)


# ================================================================
# CONFIGURATION
# ================================================================

parser = argparse.ArgumentParser(description="Run semantic search on one ACT dataset.")
parser.add_argument("--dataset", type=Path, required=True, help="Incoming-only Parquet file")
parser.add_argument("--mode", choices=("symmetric", "asymmetric"), required=True)
parser.add_argument("--log-file", type=Path, help="Log file for this run. Defaults to stderr.")
args = parser.parse_args()

if args.log_file is not None:
    args.log_file.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [pid=%(process)d] %(message)s",
    filename=args.log_file,
    encoding="utf-8",
    force=True,
)


def _log_uncaught_exception(exception_type, exception, traceback):
    """Log uncaught exceptions while delegating keyboard interrupts to the default exception handler."""
    if issubclass(exception_type, KeyboardInterrupt):
        sys.__excepthook__(exception_type, exception, traceback)
        return
    logger.error("Semantic search failed.", exc_info=(exception_type, exception, traceback))


sys.excepthook = _log_uncaught_exception

INPUT_PATH = args.dataset
MODEL_PATH = Path("/work/RP_act/ACT/Modelling/ACT-TSDAE-conversations")
QUERIES_PATH = Path("/work/RP_act/ACT/Data/sentence-pairs/queries/sentences.xlsx")
OUTPUT_PATH = Path("Pipelines/Sentence_Mining/Data") / f"{INPUT_PATH.stem}.xlsx"

TEXT_COLUMN = "msg_tekst"
QUERY_COLUMN = "text"
rng = np.random.default_rng(1849)
TOP_K = 20
# BOTTOM_K= 20
BATCH_SIZE = 32

if not MODEL_PATH.is_dir():
    logger.error("Saved model directory not found: %s", MODEL_PATH)
    raise SystemExit(1)

logger.info("Searching dataset %s in %s mode.", INPUT_PATH, args.mode)


# ================================================================
# QUERIES
# ================================================================

query_df = pd.read_excel(QUERIES_PATH, keep_default_na=False)
if QUERY_COLUMN not in query_df.columns:
    raise KeyError(
        f"Column '{QUERY_COLUMN}' was not found in the query workbook. "
        f"Available columns: {query_df.columns.tolist()}"
    )

query_text = query_df[QUERY_COLUMN].astype(str).str.strip()
queries = query_text[query_text.ne("")].tolist()
if not queries:
    raise ValueError(f"No usable queries were found in column '{QUERY_COLUMN}'.")


# ================================================================
# LOAD AND PREPARE DATA
# ================================================================

dataset_df = pd.read_parquet(INPUT_PATH)

if TEXT_COLUMN not in dataset_df.columns:
    raise KeyError(
        f"Column '{TEXT_COLUMN}' was not found in the input file. "
        f"Available columns: {dataset_df.columns.tolist()}"
    )

# Keep the original zero-based Parquet row index so results can be traced
# back to the source data.
dataset_df = dataset_df.copy()
dataset_df["source_row"] = dataset_df.index

# Remove missing and empty text.
search_df = dataset_df.dropna(subset=[TEXT_COLUMN]).copy()

search_df[TEXT_COLUMN] = (
    search_df[TEXT_COLUMN]
    .astype(str)
    .str.strip()
)

search_df = search_df[
    search_df[TEXT_COLUMN].ne("")
].reset_index(drop=True)

if search_df.empty:
    raise ValueError(
        f"No usable text was found in column '{TEXT_COLUMN}'."
    )

corpus = search_df[TEXT_COLUMN].tolist()

logger.info("Loaded %s Parquet rows.", f"{len(dataset_df):,}")
logger.info("Using %s non-empty rows of text.", f"{len(corpus):,}")
logger.info("Running %d semantic-search queries.", len(queries))


# ================================================================
# LOAD MODEL
# ================================================================

def _load_model(model_path: Path, device: str) -> SentenceTransformer:
    """Load a local Sentence Transformers model and configure its effective sequence-length limit."""
    model = SentenceTransformer(
        str(model_path.resolve()),
        device=device,
        local_files_only=True,
        similarity_fn_name=SimilarityFunction.DOT_PRODUCT,
        processor_kwargs={"fix_mistral_regex": False},
    )

    config = model[0].auto_model.config
    native_limit = model.max_seq_length

    # Calculate the architectural limit for model.
    if config.model_type == "xlm-roberta":
        max_length = (
            config.max_position_embeddings
            - config.pad_token_id
            - 1
        )

        model.max_seq_length = max_length
        model.tokenizer.model_max_length = max_length

    logger.info("Model architecture: %s", config.model_type)
    logger.info("Native sequence length: %d", native_limit)
    logger.info("Effective sequence length: %d", model.max_seq_length)

    return model


device = "cuda" if torch.cuda.is_available() else "cpu"

logger.info("Loading model: %s", MODEL_PATH)
logger.info("Using device: %s", device)

embedder = _load_model(MODEL_PATH, device=device)


# ================================================================
# CREATE EMBEDDINGS
# ================================================================

use_document_encoder = args.mode == "asymmetric" and hasattr(embedder, "encode_document")
use_query_encoder = args.mode == "asymmetric" and hasattr(embedder, "encode_query")

# Count the same prompt prefixes that the selected encoders add.
default_prompt = embedder.prompts.get(embedder.default_prompt_name, "")
document_prompt = default_prompt
if use_document_encoder:
    document_prompt = next(
        (embedder.prompts[name] for name in ("document", "passage", "corpus")
         if name in embedder.prompts),
        default_prompt,
    )
query_prompt = embedder.prompts.get("query", default_prompt) if use_query_encoder else default_prompt


def check_input_lengths(texts, row_ids, prompt, label):
    """Identify texts that will be truncated during encoding."""
    limit = embedder.max_seq_length
    truncated = 0
    max_length = 0

    if limit is None:
        raise ValueError("The model does not report a maximum input length.")

    for start in range(0, len(texts), BATCH_SIZE):
        batch = [
            (prompt + text).strip()
            for text in texts[start:start + BATCH_SIZE]
        ]

        token_ids = embedder.tokenizer(
            batch,
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )["input_ids"]

        for offset, ids in enumerate(token_ids):
            length = len(ids)
            max_length = max(max_length, length)

            if length > limit:
                truncated += 1
                row_id = row_ids[start + offset]

                logger.warning(
                    "%s %s needs %d tokens. "
                    "Truncating to %d tokens (%.2f%% lost).",
                    label,
                    row_id,
                    length,
                    limit,
                    100 * (length - limit) / length,
                )

    logger.info(
        "%s: %d/%d texts require truncation (%.4f%%). "
        "Longest sequence: %d tokens.",
        label,
        truncated,
        len(texts),
        100 * truncated / max(len(texts), 1),
        max_length,
    )


logger.info("Checking input lengths against the model limit.")
check_input_lengths(queries, range(len(queries)), query_prompt, "Query index")
check_input_lengths(corpus, search_df["source_row"].tolist(), document_prompt, "Dataset source_row")

logger.info("Embedding corpus...")

# encode_document is preferable for retrieval corpora when supported
# by the installed Sentence Transformers version.
if use_document_encoder:
    corpus_embeddings = embedder.encode_document(
        corpus,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )
else:
    corpus_embeddings = embedder.encode(
        corpus,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )

logger.info("Embedding queries...")

if use_query_encoder:
    query_embeddings = embedder.encode_query(
        queries,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )
else:
    query_embeddings = embedder.encode(
        queries,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )


# ================================================================
# SEMANTIC SEARCH
# ================================================================

top_k = min(TOP_K, len(corpus))
# bottom_k = min(BOTTOM_K, len(corpus))

SAMPLING_BANDS = {
    "high_similarity": (94, 99, 10),
    "medium_similarity": (40, 60, 10),
    "low_similarity": (10, 30, 10),
}

RANDOM_K = 10

top_hits = util.semantic_search(
    query_embeddings=query_embeddings,
    corpus_embeddings=corpus_embeddings,
    top_k=top_k,
    score_function=util.dot_score,
)

hits = []

for query_index, query_top in enumerate(top_hits):

    # Calculate similarity scores for the entire corpus.
    scores = util.dot_score(
        query_embeddings[query_index:query_index + 1],
        corpus_embeddings,
    ).squeeze(0).detach().cpu().numpy()

    query_hits = []
    available = np.ones(len(scores), dtype=bool)

    # Preserve top-k results.
    for rank, hit in enumerate(query_top, start=1):
        hit["sampling_strategy"] = "top_k"
        hit["rank"] = rank

        available[hit["corpus_id"]] = False
        query_hits.append(hit)

    # Sample from each similarity band.
    for strategy, (lower, upper, k) in SAMPLING_BANDS.items():

        lower_score, upper_score = np.percentile(
            scores, [lower, upper]
        )

        candidates = np.flatnonzero(
            (scores >= lower_score)
            & (scores < upper_score)
            & available
        )

        sampled = rng.choice(
            candidates,
            size=min(k, len(candidates)),
            replace=False,
        )

        # Sort sampled candidates by descending similarity.
        sampled = sampled[np.argsort(scores[sampled])[::-1]]

        for rank, corpus_id in enumerate(sampled, start=1):
            query_hits.append({
                "corpus_id": int(corpus_id),
                "score": float(scores[corpus_id]),
                "sampling_strategy": strategy,
                "rank": rank,
            })

            available[corpus_id] = False

    hits.append(query_hits)


# ================================================================
# TRANSFORM RESULTS
# ================================================================

def transform_hits(
    hits,
    queries,
    corpus_df,
    text_column,
):
    """
    Convert Sentence Transformers search output into a DataFrame.

    The corpus_id returned by semantic_search is a positional index
    into corpus_df, so .iloc is used rather than .loc.
    """

    results = []

    for query_index, query_hits in enumerate(hits):
        query_text = queries[query_index]

        for hit in query_hits:
            corpus_id = int(hit["corpus_id"])
            source_row = corpus_df.iloc[corpus_id]

            result = {
                "query_index": query_index,
                "query_text": query_text,
                "rank": hit["rank"],
                "similarity_score": float(hit["score"]),
                "corpus_id": corpus_id,
                "source_row": int(source_row["source_row"]),
                "corpus_text": source_row[text_column],
                "sampling_strategy": hit["sampling_strategy"],

                # Empty fields for manual coding
                "relevant": "",
                "stance": "",
                "include_final": "",
                "coder_notes": "",
            }

            # Add all original metadata columns to the result.
            for column in corpus_df.columns:
                if column not in {
                    text_column,
                    "source_row",
                }:
                    result[f"source_{column}"] = source_row[column]

            results.append(result)

    return pd.DataFrame(results)


results_df = transform_hits(
    hits=hits,
    queries=queries,
    corpus_df=search_df,
    text_column=TEXT_COLUMN,
)


# ================================================================
# OPTIONAL QUALITY-CONTROL INFORMATION
# ================================================================

# Count how often the exact same source row appears across queries.
results_df["duplicate_chunk_count"] = (
    results_df
    .groupby("corpus_id")["corpus_id"]
    .transform("size")
)

# Make coding columns appear close to the passage and score.
preferred_columns = [
    "query_index",
    "query_text",
    "rank",
    "similarity_score",
    "corpus_text",
    "relevant",
    "stance",
    "include_final",
    "coder_notes",
    "source_row",
    "corpus_id",
    "duplicate_chunk_count",
]

remaining_columns = [
    column
    for column in results_df.columns
    if column not in preferred_columns
]

results_df = results_df[
    preferred_columns + remaining_columns
]


# ================================================================
# QUERY SUMMARY
# ================================================================

query_summary_df = (
    results_df
    .groupby(
        ["query_index", "query_text", "sampling_strategy"],
        as_index=False,
    )
    .agg(
        retrieved_passages=("corpus_id", "size"),
        highest_score=("similarity_score", "max"),
        lowest_score=("similarity_score", "min"),
        mean_score=("similarity_score", "mean"),
        median_similarity=("similarity_score", "median")
    )
)


# ================================================================
# EXPORT TO EXCEL
# ================================================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Remove timezone information for Excel compatibility.
for df in (results_df, query_summary_df):
    for col in df.select_dtypes(include=["datetimetz"]).columns:
        logger.info(
            "Removing timezone information from column: %s",
            col,
        )
        df[col] = df[col].dt.tz_localize(None)

with pd.ExcelWriter(
    OUTPUT_PATH,
    engine="openpyxl",
) as writer:

    results_df.to_excel(
        writer,
        sheet_name="validation",
        index=False,
    )

    query_summary_df.to_excel(
        writer,
        sheet_name="query_summary",
        index=False,
    )

    pd.DataFrame(
        {
            "query_index": range(len(queries)),
            "query_text": queries,
        }
    ).to_excel(
        writer,
        sheet_name="queries",
        index=False,
    )

    # Basic formatting for easier manual review.
    validation_sheet = writer.sheets["validation"]

    validation_sheet.freeze_panes = "A2"
    validation_sheet.auto_filter.ref = validation_sheet.dimensions

    widths = {
        "A": 12,  # query_index
        "B": 100,  # query_text
        "C": 8,   # rank
        "D": 18,  # similarity_score
        "E": 100, # corpus_text
        "F": 12,  # relevant
        "G": 18,  # stance
        "H": 14,  # include_final
        "I": 45,  # coder_notes
        "J": 12,  # source_row
        "K": 12,  # corpus_id
        "L": 20,  # duplicate count
    }

    for column_letter, width in widths.items():
        validation_sheet.column_dimensions[column_letter].width = width

    # Wrap long text fields.
    wrap = Alignment(wrap_text=True, vertical="top")
    for row in validation_sheet.iter_rows(min_row=2):
        for column_index in (1, 4, 8):
            row[column_index].alignment = wrap

    # Keep formula-looking queries and passages as literal text.
    for sheet in writer.sheets.values():
        for row in sheet.iter_rows():
            for cell in row:
                if cell.data_type == "f":
                    cell.data_type = "s"


# ================================================================
# FINISHED
# ================================================================

logger.info("Semantic search completed.")
logger.info("Retrieved %s query-passage pairs.", f"{len(results_df):,}")
logger.info("Results written to: %s", OUTPUT_PATH)
