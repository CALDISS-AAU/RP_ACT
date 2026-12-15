# Kwic Pipeline README

## Purpose

The Kwic pipeline analyses keywords in context (KWIC) in ACT messages. It finds mentions of relations, arenas, and configured topic keywords, then summarises the words that appear in the same sentences.

The pipeline:

1. Finds keyword occurrences and extracts their sentence context.
2. Summarises the most frequent context words overall and by demographic group.
3. Creates an Excel workbook for exploring the summaries.

---

## Input Data

### Messages

The pipeline expects an advisor-free message-level Parquet dataset at:

```text
Data/Clean_Combine/message_data_without_advisors.parquet
```

It reads the `msg_tekst`, `gender`, and `age_group` columns.

### Ranked Keywords

The pipeline reads two semicolon-delimited CSV files:

```text
Data/Derive_Relations_And_Arenas/arenas_comparison.csv
Data/Derive_Relations_And_Arenas/relations_comparison.csv
```

Each file must contain `primary_word` and `Total__rank`. The pipeline selects keywords ranked 20 or better in each file by default.

### Topic Keywords

The `topics` mapping in `kwic_main.py` defines keyword lists for relations, arenas, and combined topics. These lists are searched alongside the ranked keywords.

---

## Pipeline Steps

### 1. KWIC Table Generation

Implemented by `generate_kwic_table()` in `Functions/generate_kwic_table.py`.

The table generation step:

- Analyses non-empty message text with the Danish spaCy model `da_core_news_trf`.
- Matches keywords against token lemmas and records the original matched word and the full sentence containing it.
- Collects context words from the same sentence. By default, it keeps alphabetic nouns, adjectives, and verbs and excludes stop words and the matched token.
- Writes one CSV row per match within a keyword category, including gender and age group.

### 2. KWIC Summary

Implemented by `summarise_kwic_table()` in `Functions/summarise_kwic_table.py`.

The summary step:

- Counts context-word occurrences for each keyword across its matching sentences.
- Summarises the ranked relation and arena keywords and the configured topic lists.
- Produces overall summaries and summaries by gender, age group, and combinations of the two.
- Keeps the ten most frequent context words per keyword and group by default and writes their counts to JSON.

### 3. Excel Workbook Generation

Implemented by `build_xlsx()` in `Functions/build_xlsx.py`.

The workbook step:

- Reads the KWIC summary, the KWIC table, and the ranked keyword CSVs.
- Creates separate worksheets for relations, arenas, and combined topics.
- Adds dropdowns for gender, age group, and topic so readers can explore keyword and context-word counts.

---

## Outputs

### Data

| Output | Path |
| --- | --- |
| KWIC table | `Pipelines/Kwic/Data/Full_Sentence/kwic_table_msgs.csv` |
| Context-word summary | `Pipelines/Kwic/Data/Full_Sentence/kwic_summary_msgs.json` |
| Excel workbook | `/work/RP_act/ACT/Output/Kwic/keywords_in_context.xlsx` |

The KWIC table contains full sentences from the input messages.

### Logs

The pipeline writes timestamped logs under `Pipelines/Kwic/Logs/`.

| Log | Contents |
| --- | --- |
| `generate_kwic_table_msgs_<timestamp>.log` | Keyword selection, message processing, and KWIC table export |
| `summarise_kwic_table_msgs_<timestamp>.log` | Context-word counting and JSON summary export |

---

## Running the Pipeline

Run from the ACT project root with Python 3.12 or later:

```bash
uv run python -m Pipelines.Kwic.kwic_main
```

Input and output paths, keyword rank cutoffs, context-word filters, and topic lists are configured in `kwic_main.py`.