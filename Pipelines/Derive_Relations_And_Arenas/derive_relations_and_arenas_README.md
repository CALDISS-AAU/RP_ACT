# Derive_Relations_And_Arenas Pipeline README

## Purpose

The Derive_Relations_And_Arenas pipeline identifies words and phrases that refer to relations and arenas in ACT conversations. Relations are the people and social relationships mentioned in the text. Arenas are the settings or contexts in which those interactions take place.

The pipeline:

1. Uses keyword frequencies to identify candidate words.
2. Uses spaCy to extract phrases and count how many conversations mention each primary word.
3. Builds Excel workbooks that compare relations and arenas across conversation groups.

---

## Input Data

### Conversations

The keyword and spaCy steps read an advisor-free conversation-level Parquet dataset from:

```text
Data/Clean_Combine/conversation_data_without_advisors.parquet
```

The spaCy step uses `msg_tekst`, `conversation_code`, `gender`, and `age_group`.

### Word Categories

The pipeline loads the word categories from:

```text
Pipelines/Derive_Relations_And_Arenas/Functions/word_categories.json
```

The category file contains lists for `arenas`, `maybe_arenas`, `relations`, `maybe_relations`, and `neither`. The spaCy step groups primary words using these lists, and the comparison step produces workbooks for `arenas` and `relations`.

### Saved spaCy Summaries

The comparison step reads the JSON files written by the spaCy step under `Pipelines/Derive_Relations_And_Arenas/Data/`. It uses `summary_conversation_count_without_phrases.json` for word counts and `relations_and_arenas_pr_conversation.json` for the number of analysed conversations in each group. The `Total` group summary is required.

---

## Pipeline Steps

### 1. Keyword Search

Implemented by `derive_from_keyword_search()` in `Functions/keyword_search.py`.

The keyword search step:

- Tokenises conversation text and excludes Danish stop words and the configured additions.
- Counts total word occurrences and the number of conversations containing each word.
- Applies the configured frequency thresholds.
- Exports ranked word lists for all conversations and selected gender and age groups.

### 2. spaCy Search

Implemented by `derive_from_spacy_search()` in `Functions/spaCy_search.py`.

The spaCy step:

- Analyses non-empty conversation text with the Danish `da_core_news_trf` model.
- Extracts phrases around nouns and nominal modifiers and uses each phrase head's lemma as the primary word when available.
- Applies the configured word categories and counts how many conversations mention each primary word.
- Exports token details and JSON summaries for the full dataset, gender groups, age groups, and combinations of gender and age group.

### 3. Comparison Workbooks

Implemented by `generate_comparison_workbooks()` in `Functions/compare_relations_and_arenas.py`.

The comparison step:

- Reads the saved spaCy summaries and ranks words by conversation count within each group.
- Calculates the percentage of analysed conversations in each group that mention each word. Percentages are blank when the conversation total is missing or zero.
- Writes separate workbooks for relations and arenas, each with group worksheets and cross-group summaries for ranks and percentages.

---

## Outputs

### Data

The keyword and comparison workbooks are written to `Data/Derive_Relations_And_Arenas/`.

| File | Contents |
| --- | --- |
| `counts.xlsx` | Ranked keyword lists based on total occurrences and conversation counts |
| `arenas_comparison.xlsx` | Arena word counts, percentages, and ranks by group |
| `relations_comparison.xlsx` | Relation word counts, percentages, and ranks by group |

The spaCy step writes the following files in each group subdirectory under `Pipelines/Derive_Relations_And_Arenas/Data/`.

| File | Contents |
| --- | --- |
| `spacy_tokens.csv` | Token details and extracted phrases |
| `relations_and_arenas_pr_conversation.json` | Extracted phrases and counts for each conversation |
| `summary_count.json` | Phrase occurrence totals |
| `summary_conversation_count.json` | Conversation counts by primary word, with phrase details |
| `summary_conversation_count_without_phrases.json` | Conversation counts by primary word, grouped by category |

### Logs

The spaCy and workbook comparison steps log progress to:

```text
Pipelines/Derive_Relations_And_Arenas/Logs/derive_relations_and_arenas.log
```

---

## Running the Pipeline

Run from the ACT project root with Python 3.12 or later:

```bash
uv run python -m Pipelines.Derive_Relations_And_Arenas.derive_relations_and_arenas_main
```