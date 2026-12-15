# Sentence_Mining Pipeline README

## Purpose

The Sentence_Mining pipeline retrieves semantically similar passages from ACT datasets and identifies additional corpus-corpus sentence pairs based on their embedding similarities. The resulting Excel workbooks provide candidate sentence pairs, similarity scores, source references, and fields for manual validation and coding.

The workflow consists of the following stages:

1. Load and prepare the dataset and search queries.
2. Load the sentence embedding model and check input lengths.
3. Generate normalized corpus and query embeddings.
4. Retrieve and sample query-corpus matches across different similarity levels.
5. Transform the search results, calculate summary statistics, and export the results for manual validation.
6. Load the semantic search results and corresponding corpus embeddings.
7. Extract corpus-corpus pairs that exhibit a positive similarity gain.
8. Deduplicate corpus-corpus pairs.
9. Export the corpus-corpus matches to Excel.

---

## Input Data

### ACT Datasets

Semantic search uses Parquet files supplied through the `--dataset` argument.

The dataset must contain the `msg_tekst` column, which provides the text used for embedding and semantic search. Additional dataset columns are retained as source metadata in the search results.

The supplied semantic search runners use datasets located in:

```text
/work/RP_act/ACT/Data/Clean_Combine/
```

| Dataset | Search mode | Runner |
|---|---|---|
| `message_data_without_advisors.parquet` | `symmetric` | `messages.sh` |
| `collapsed_messages_data_without_advisors.parquet` | `symmetric` | `collapsed.sh` |
| `collapsed_messages_data.parquet` | `symmetric` | `collapsed_WA.sh` |
| `conversation_data_without_advisors.parquet` | `asymmetric` | `conversations.sh` |
| `conversation_data.parquet` | `asymmetric` | `conversation_WA.sh` |

The dataset path and search mode can be changed using the `--dataset` and `--mode` arguments, respectively.

### Search Queries

Search queries are loaded from the Excel workbook configured by `QUERIES_PATH`:

```text
/work/RP_act/ACT/Data/sentence-pairs/queries/sentences.xlsx
```

The workbook must contain the `text` column, as specified by `QUERY_COLUMN`.

Query texts are converted to strings, stripped of surrounding whitespace, and filtered to exclude empty strings.

### Sentence Embedding Model

The locally saved Sentence Transformers model is configured by `MODEL_PATH`:

```text
/work/RP_act/ACT/Modelling/ACT-TSDAE-conversations
```

The model is loaded using local files only and configured to use dot-product similarity.

CUDA is used when available; otherwise, the model runs on the CPU.

### Semantic Search Results

Corpus-pair mining reads an Excel workbook supplied through the `--input-path` argument.

The workbook must contain a sheet named `validation` with the following columns:

| Column | Description |
|---|---|
| `query_index` | Positional identifier of the search query. |
| `query_text` | Text of the search query. |
| `corpus_id` | Positional identifier of the corpus embedding. |
| `source_row` | Original dataset row reference. |
| `corpus_text` | Text of the retrieved corpus passage. |
| `similarity_score` | Similarity between the query and corpus passage. |
| `sampling_strategy` | Strategy used to retrieve the passage. |

These columns are produced by the semantic search component.

### Corpus Embeddings

Corpus-pair mining requires a NumPy embedding file (`.npy`), supplied through the `--embedding-path` argument.

The embedding array must correspond to the corpus used during semantic search, with embedding rows matching the positional identifiers stored in `corpus_id`.

The embeddings are loaded using read-only memory mapping.

The semantic search component creates corpus embeddings in memory but does not export them to a NumPy file. A corresponding embedding file must therefore be available before corpus-pair mining can run.

---

## Pipeline Steps

### 1. Load and Prepare Queries and Corpus

**Source:** `Functions/semantic_search.py`  
**Function:** Module-level execution.

- Load queries from the workbook configured by `QUERIES_PATH`.
- Remove empty query texts.
- Load the dataset supplied through `--dataset`.
- Preserve the original dataset index in `source_row`.
- Remove missing and empty values from the configured `TEXT_COLUMN` (`msg_tekst`).
- Reset the filtered corpus index to establish positional corpus identifiers.

### 2. Load the Model and Check Input Lengths

**Source:** `Functions/semantic_search.py`  
**Functions:** `_load_model()`, `check_input_lengths()`.

- Load the locally saved Sentence Transformers model.
- Select CUDA or CPU according to availability.
- For XLM-RoBERTa models, calculate and apply the architectural sequence-length limit.
- Determine the prompt prefixes associated with the selected encoding methods.
- Tokenize queries and corpus passages to identify inputs exceeding the model's sequence-length limit.
- Log truncation warnings, estimated token loss, and sequence-length statistics.

### 3. Generate Corpus and Query Embeddings

**Source:** `Functions/semantic_search.py`  
**Function:** Module-level execution.

- Generate normalized embeddings using a batch size of `32`, configured by `BATCH_SIZE`.
- In `symmetric` mode, use the standard `encode()` method for both queries and corpus passages.
- In `asymmetric` mode, use `encode_document()` and `encode_query()` where supported, falling back to `encode()` otherwise.
- Retain the generated embeddings as tensors for semantic search.

### 4. Retrieve and Sample Semantic Matches

**Source:** `Functions/semantic_search.py`  
**Function:** Module-level execution.

- Retrieve up to `20` highest-scoring corpus passages per query, configured by `TOP_K`.
- Calculate dot-product similarity scores between each query and the entire corpus.
- Sample additional passages from the similarity percentile bands configured by `SAMPLING_BANDS`.
- Exclude passages already selected for the same query.
- Sample without replacement using a NumPy random generator initialized with seed `1849`.
- Sort sampled passages within each similarity band by descending similarity score.
- Assign ranks and sampling strategy labels to retrieved passages.

| Sampling strategy | Similarity percentile band | Maximum passages per query |
|---|---|---:|
| `top_k` | Highest-scoring passages | 20 |
| `high_similarity` | 94th–99th | 10 |
| `medium_similarity` | 40th–60th | 10 |
| `low_similarity` | 10th–30th | 10 |

Each similarity band includes its lower score boundary and excludes its upper score boundary. Fewer passages may be retrieved when insufficient eligible candidates are available.

### 5. Transform and Summarize Search Results

**Source:** `Functions/semantic_search.py`  
**Function:** `transform_hits()` and subsequent module-level execution.

- Convert retrieved matches into a DataFrame containing query texts, corpus texts, ranks, similarity scores, and source references.
- Use `corpus_id` to retrieve passages by their positional index in the filtered corpus.
- Retain additional source metadata with the `source_` prefix.
- Add empty fields for manual coding: `relevant`, `stance`, `include_final`, and `coder_notes`.
- Calculate `duplicate_chunk_count` to identify how often each corpus passage appears across the retrieved results.
- Calculate passage counts and similarity statistics for each query and sampling strategy.

### 6. Export Semantic Search Results

**Source:** `Functions/semantic_search.py`  
**Function:** Module-level execution.

- Remove timezone information from timezone-aware datetime columns in the results and summary DataFrames for Excel compatibility.
- Export the validation results, query summary, and search queries to an Excel workbook.
- Apply column widths, text wrapping, filtering, and frozen headers to the `validation` sheet.
- Preserve formula-looking cell contents as literal text.
- Log the number of retrieved query-passage pairs and the output path.

### 7. Load Search Results and Corpus Embeddings

**Source:** `Functions/corpus_pair_mining.py`  
**Function:** `load_results()`.

- Load the `validation` sheet from the workbook supplied through `--input-path`.
- Load the corpus embeddings supplied through `--embedding-path` using read-only memory mapping.
- Print the embedding array shape and number of candidate rows.

### 8. Extract Corpus-Corpus Pairs

**Source:** `Functions/corpus_pair_mining.py`  
**Functions:** `extract_corpus_pairs()`, `calculate_pairwise_scores()`.

- Group semantic search results by `query_index`.
- Remove duplicate `corpus_id` values within each query group.
- Retrieve the corresponding corpus embeddings.
- Calculate pairwise dot-product similarity scores between corpus passages.
- Compare each unique pair within the query group.
- Calculate `similarity_gain` as the corpus-corpus similarity minus the higher of the two original query-corpus similarity scores.
- Retain pairs where `similarity_gain` is strictly greater than zero.
- Store sentence texts, corpus identifiers, source row references, similarity scores, and original sampling strategies.
- Assign the `pair_origin` value `corpus_corpus`.
- Add empty fields for manual coding.

### 9. Deduplicate Corpus-Corpus Pairs

**Source:** `Functions/corpus_pair_mining.py`  
**Function:** `deduplicate_pairs()`.

- Construct an order-independent pair identifier from `corpus_id_1` and `corpus_id_2`.
- Sort pairs by descending `similarity_gain`.
- Retain the highest-gain occurrence of each unique corpus-corpus pair.
- Remove the temporary pair identifier and reset the DataFrame index.
- Print the number of unique corpus-corpus pairs.

The deduplicated DataFrame is returned to the corpus-pair mining entry point. The current entry point retains this DataFrame separately from the original extracted pairs.

### 10. Export Corpus-Corpus Matches

**Source:** `Functions/corpus_pair_mining.py`  
**Function:** `export_results()`.

- Export corpus-corpus pairs to the Excel workbook specified by `--output-path`.
- Write the results to the `corpus-corpus-matches` sheet without the DataFrame index.
- Print the output path.

The current entry point passes the original extracted `corpus_pairs_df` to the export function rather than the deduplicated `corpus_pairs` DataFrame. Consequently, the exported workbook may contain duplicate corpus-corpus pairs.

---

## Outputs

### Data

Semantic search results are written to:

```text
Pipelines/Sentence_Mining/Data/
```

The output filename is derived from the input dataset's filename stem.

| Input dataset | Output workbook |
|---|---|
| `message_data_without_advisors.parquet` | `message_data_without_advisors.xlsx` |
| `collapsed_messages_data_without_advisors.parquet` | `collapsed_messages_data_without_advisors.xlsx` |
| `collapsed_messages_data.parquet` | `collapsed_messages_data.xlsx` |
| `conversation_data_without_advisors.parquet` | `conversation_data_without_advisors.xlsx` |
| `conversation_data.parquet` | `conversation_data.xlsx` |

Each semantic search workbook contains the following sheets:

| Sheet | Description |
|---|---|
| `validation` | Retrieved query-corpus matches, similarity scores, ranks, source metadata, sampling strategies, duplicate counts, and manual coding fields. |
| `query_summary` | Retrieved passage counts and highest, lowest, mean, and median similarity scores for each query and sampling strategy. |
| `queries` | Search queries and their positional identifiers. |

Corpus-pair mining writes its output workbook to the path supplied through `--output-path`.

The workbook contains the `corpus-corpus-matches` sheet with the following fields:

| Fields | Description |
|---|---|
| `query_index`, `query_text` | Original search query associated with the pair. |
| `corpus_id_1`, `corpus_id_2` | Positional corpus identifiers. |
| `source_row_1`, `source_row_2` | Original dataset row references. |
| `sentence_1`, `sentence_2` | Texts of the paired corpus passages. |
| `similarity_score` | Pairwise corpus-corpus similarity score. |
| `query_score_1`, `query_score_2` | Original query-corpus similarity scores. |
| `similarity_gain` | Difference between the corpus-corpus similarity and the higher original query-corpus similarity. |
| `sampling_strategy_1`, `sampling_strategy_2` | Original sampling strategies. |
| `pair_origin` | Pair origin, set to `corpus_corpus`. |
| `relevant`, `stance`, `include_final`, `coder_notes` | Empty fields for manual coding. |

No intermediate embedding files or separate deduplicated corpus-pair files are exported by the supplied scripts.

### Logs

The supplied semantic search runners write logs to:

```text
Pipelines/Sentence_Mining/Logs/
```

| Log filename pattern | Description |
|---|---|
| `sematic_search_msg_<timestamp>.log` | Message-level semantic search. |
| `sematic_search_col_msg_<timestamp>.log` | Collapsed-message-level semantic search. |
| `sematic_search_conv_<timestamp>.log` | Conversation-level semantic search. |

Timestamps use the format `%y-%m-%d-%H:%M` in the `Europe/Copenhagen` timezone. The runners attempt to use a randomly suffixed filename if the initial log filename cannot be reserved.

Semantic search logs record:

- Dataset paths and search modes.
- Loaded dataset, corpus, and query counts.
- Model architecture, sequence-length limits, and selected device.
- Input truncation warnings and statistics.
- Corpus and query embedding progress.
- Export-related information and retrieved pair counts.
- Uncaught exceptions, excluding keyboard interrupts.

When running semantic search directly, the log destination is controlled by `--log-file`. If omitted, logging is directed to standard error.

Corpus-pair mining prints progress information to the terminal and does not produce dedicated log files.

The substantive workflow does not assemble a combined pipeline log.

---

## Running the Pipeline

Run the scripts from the project root. The supplied semantic search runners use the following working directory:

```text
/work/RP_ACT
```

The runtime environment requires:

- Python and `uv`.
- `pandas`.
- `numpy`.
- `torch`.
- `sentence-transformers`.
- `openpyxl`.
- A Parquet engine supported by `pandas`.
- The locally saved Sentence Transformers model.
- The configured query workbook and input dataset.
- A corresponding corpus embedding file for corpus-pair mining.

CUDA is optional. The model runs on the CPU when CUDA is unavailable.

### Semantic Search

The supplied Bash runners configure the dataset, search mode, and log destination. They use `uv run --no-sync` and therefore require the runtime environment to be prepared in advance.

| Dataset | Command |
|---|---|
| Messages without advisors | `bash Pipelines/Sentence_Mining/Runners/Semantic_Search/messages.sh` |
| Collapsed messages without advisors | `bash Pipelines/Sentence_Mining/Runners/Semantic_Search/collapsed.sh` |
| Collapsed messages with advisors | `bash Pipelines/Sentence_Mining/Runners/Semantic_Search/collapsed_WA.sh` |
| Conversations without advisors | `bash Pipelines/Sentence_Mining/Runners/Semantic_Search/conversations.sh` |
| Conversations with advisors | `bash Pipelines/Sentence_Mining/Runners/Semantic_Search/conversation_WA.sh` |

Alternatively, run semantic search directly. The following command uses the configuration from the message-level runner:

```sh
uv run --no-sync python3 Pipelines/Sentence_Mining/Functions/semantic_search.py \
    --dataset "/work/RP_act/ACT/Data/Clean_Combine/message_data_without_advisors.parquet" \
    --mode symmetric
```

Add `--log-file` followed by the desired log path to write logs to a file.

### Corpus-Pair Mining

After semantic search, run corpus-pair mining using the generated workbook and the corresponding corpus embedding file.

The `--input-path` and `--embedding-path` arguments are required by the argument parser. The `--output-path` argument must also be supplied for a successful export.

The following command uses the message-level search workbook and the embedding and output paths provided in the commented configuration of `corpus_pair_mining_main.py`. The embedding file must already exist and correspond to the filtered search corpus.

```sh
uv run python -m Pipelines.Sentence_Mining.corpus_pair_mining_main \
    --input-path "Pipelines/Sentence_Mining/Data/message_data_without_advisors.xlsx" \
    --embedding-path "/work/RP_act/ACT/Data/embeddings/msg_lvl_WoA.npy" \
    --output-path "Pipelines/Sentence_Mining/Results/Corpus_Mining/msg_WoA_corpus_pairs.xlsx"
```