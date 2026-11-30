# ================================================================
# IMPORTS
# ================================================================

import argparse
import logging
import sys
from pathlib import Path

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
TOP_K = 20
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
queries = query_text[query_text.ne("")].head(30).tolist()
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
    return SentenceTransformer(
        str(model_path.resolve()),
        device=device,
        local_files_only=True,
        similarity_fn_name=SimilarityFunction.DOT_PRODUCT,
    )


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
    """Check full texts before encoding, including prompts and special tokens."""
    limit = embedder.max_seq_length
    if limit is None:
        raise ValueError("The model does not report a maximum input length.")

    for start in range(0, len(texts), BATCH_SIZE):
        batch = [(prompt + text).strip() for text in texts[start:start + BATCH_SIZE]]
        token_ids = embedder.tokenizer(batch, add_special_tokens=True, truncation=False)["input_ids"]
        for offset, ids in enumerate(token_ids):
            if len(ids) > limit:
                row_id = row_ids[start + offset]
                logger.error(
                    "%s %s needs %d tokens, but the model accepts at most %d. "
                    "Full-text search stopped before encoding.",
                    label,
                    row_id,
                    len(ids),
                    limit,
                )
                raise SystemExit(1)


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

hits = util.semantic_search(
    query_embeddings=query_embeddings,
    corpus_embeddings=corpus_embeddings,
    top_k=top_k,
    score_function=util.dot_score,
)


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

        for rank, hit in enumerate(query_hits, start=1):
            corpus_id = int(hit["corpus_id"])
            source_row = corpus_df.iloc[corpus_id]

            result = {
                "query_index": query_index,
                "query_text": query_text,
                "rank": rank,
                "similarity_score": float(hit["score"]),
                "corpus_id": corpus_id,
                "source_row": int(source_row["source_row"]),
                "corpus_text": source_row[text_column],

                # Empty fields for manual coding
                "relevant": "",
                "stance": "",
                "include_final": "",
                "coder_notes": "",
            }

            # Add all original metadata columns to the result.
            # The text itself and source_row are already included above.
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
        ["query_index", "query_text"],
        as_index=False,
    )
    .agg(
        retrieved_passages=("corpus_id", "size"),
        highest_score=("similarity_score", "max"),
        lowest_score=("similarity_score", "min"),
        mean_score=("similarity_score", "mean"),
    )
)


# ================================================================
# EXPORT TO EXCEL
# ================================================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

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
        "B": 55,  # query_text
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
