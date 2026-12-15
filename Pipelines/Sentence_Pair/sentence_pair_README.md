# Sentence_Pair Pipeline README

## Purpose

The Sentence_Pair pipeline extracts manually selected text passages from RTF files and associates them with their original conversation identifiers using a JSON mapping file. The extracted passages are cleaned, validated, and exported to an Excel workbook containing seed sentences for subsequent sentence-pair mining and semantic search.

The workflow consists of the following stages:

1. Load the conversation code mapping and convert the RTF files to plain text.
2. Identify and parse conversation blocks.
3. Resolve demographic groups and conversation identifiers.
4. Extract and clean individual reference passages.
5. Validate the extracted references and conversation mappings.
6. Export the extracted seed sentences to an Excel workbook.

---

## Input Data

### RTF Files

The pipeline reads two RTF files containing selected conversation passages:

```text
/work/RP_act/ACT/Data/sentence-pairs/raw/Valg til CALDISS_PF_EF.rtf
/work/RP_act/ACT/Data/sentence-pairs/raw/Valg til CALDISS_PM_EM_TM_O_TF.rtf
```

The files are specified through the `rtf_files` argument in `query_sentences_main.py`.

The extracted plain text must contain conversation headers following the structure:

```text
<Files\group\conversation_001>
```

Conversation headers may use forward slashes or backslashes as path separators. Conversation names may also contain numeric suffixes, such as `conversation_001 (2)`.

Within each conversation block, individual passages must be preceded by numbered reference headers, such as `Reference 1` and `Reference 2`.

Conversation group names must correspond to the gender and age categories defined in the conversation code mapping or use the special group name `other`.

### Conversation Code Mapping

The pipeline loads the following JSON file:

```text
/work/RP_act/ACT/Output/Conversation_Extraction/Stratified_Conversations/conversation_code_mapping.json
```

The file is specified through the `mapping_path` argument in `query_sentences_main.py`.

The mapping must follow a nested structure organized by gender, age group, and conversation name:

```json
{
    "gender": {
        "age_group": {
            "conversation_001": "conversation_identifier"
        }
    }
}
```

The mapped value provides the `samtaleID` associated with each extracted passage.

Conversation names are looked up without optional numeric suffixes.

Conversations belonging to the `other` group are assigned `other` as their gender and `unknown` as their age group, without a corresponding `samtaleID`.

---

## Pipeline Steps

### 1. Load Input Data

**Source:** `Functions/extract_seed_sentence.py`  
**Function:** `extract_sentences()`

- Load the conversation code mapping from the JSON file.
- Read each RTF file using UTF-8 encoding, ignoring decoding errors.
- Convert the RTF content to plain text using `rtf_to_text()`.

### 2. Parse Conversation Blocks

**Source:** `Functions/extract_seed_sentence.py`  
**Function:** `extract_sentences()`

- Identify conversation and reference headers using regular expressions.
- Split each document into conversation blocks containing the group name, conversation name, and reference content.
- Print the number of detected conversation headers, parsed conversations, and reference headers for each file.
- Verify that all detected conversation headers have been parsed.
- Raise a `ValueError` if the detected and parsed conversation counts differ.

### 3. Resolve Conversation Identifiers

**Source:** `Functions/extract_seed_sentence.py`  
**Function:** `extract_sentences()`

- Normalize conversation group names by converting them to lowercase and standardizing whitespace.
- Match group names against the gender and age categories defined in the JSON mapping.
- Accept group names in either age-gender or gender-age order.
- Raise a `ValueError` if a group cannot be matched uniquely.
- Remove optional numeric suffixes from conversation names before looking up `samtaleID`.
- Construct an `internal id` using the gender, age group without spaces, and conversation number.
- Preserve optional conversation suffixes in the internal identifier.

For example, the generated identifiers may follow these formats:

```text
male_preteen_001
male_preteen_001 (2)
```

Conversations in the `other` group are processed without a mapped `samtaleID`.

### 4. Extract and Clean Reference Passages

**Source:** `Functions/extract_seed_sentence.py`  
**Functions:** `extract_sentences()`, `clean_text()`

- Split each conversation block into individual numbered references.
- Compare the number of extracted references with the number of detected reference headers.
- Print diagnostic messages for reference count mismatches and conversations without references.
- Replace invalid Unicode surrogate characters and normalize whitespace using `clean_text()`.
- Skip empty reference passages.
- Store each non-empty reference together with its `internal id` and `samtaleID`.

Each reference is retained as a complete text passage rather than being split into individual grammatical sentences.

### 5. Validate and Summarize Extraction Results

**Source:** `Functions/extract_seed_sentence.py` and `query_sentences_main.py`  
**Functions:** `extract_sentences()`, `main()`

- Raise a `ValueError` if no non-empty references are extracted.
- Assemble the extracted passages into a DataFrame.
- Report the number of processed conversation headers, extracted references, unique internal identifiers, and missing `samtaleID` values.
- Identify internal identifiers occurring in multiple conversation headers.
- Identify processed conversation identifiers without extracted references.
- Calculate descriptive statistics for the number of references per internal identifier.
- Report missing conversation mappings by internal identifier.
- Display the ten internal identifiers with the highest reference counts.

The validation checks provide diagnostic information without removing duplicate passages or duplicate internal identifiers from the extracted dataset.

### 6. Export Seed Sentences

**Source:** `query_sentences_main.py`  
**Function:** `main()`

- Export the validated DataFrame to an Excel workbook.
- Retain the extracted text passages and conversation identifiers.
- Exclude the DataFrame index from the exported workbook.

---

## Outputs

### Data

The pipeline exports the extracted seed sentences to:

```text
/work/RP_act/ACT/Data/sentence-pairs/queries/sentences.xlsx
```

The output path is specified directly in the `df.to_excel()` call in `query_sentences_main.py`.

The workbook contains the following columns:

| Column | Description |
|---|---|
| `internal id` | Generated conversation identifier combining gender, age group, and conversation number, including any optional numeric suffix. |
| `text` | Cleaned text passage extracted from an individual RTF reference. |
| `samtaleID` | Original conversation identifier retrieved from the JSON mapping. Missing for conversations belonging to the `other` group. |

Each row represents one non-empty extracted reference passage.

Duplicate passages and multiple references associated with the same conversation are retained.

No intermediate data files are exported.

### Logs

The pipeline does not produce dedicated log files.

Progress, extraction statistics, validation summaries, and diagnostic messages are printed directly to the terminal. These include:

- Detected and parsed conversation counts for each RTF file.
- Detected reference counts.
- Reference count mismatches.
- Conversations without references.
- Empty reference passages.
- Total extracted references and unique internal identifiers.
- Missing conversation mappings.
- Repeated internal identifiers.
- Conversations without extracted references.
- Descriptive statistics for references per conversation.

---

## Running the Pipeline

Run the entry-point script directly from the project root.

The pipeline requires:

- Python 3.9 or later.
- `pandas`.
- `striprtf`.
- An Excel writer engine supported by `pandas`, such as `openpyxl` or `xlsxwriter`.
- Access to the configured RTF files and JSON mapping file.
- An existing, writable output directory.

Input and output paths are configured directly in `query_sentences_main.py`. The pipeline does not accept command-line arguments.

Run the pipeline using:

```sh
python Pipelines/Sentence_Pair/query_sentences_main.py
```