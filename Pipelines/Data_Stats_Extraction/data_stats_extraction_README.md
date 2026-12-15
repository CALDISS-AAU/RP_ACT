# Data_Stats_Extraction Pipeline README

## Purpose

The Data_Stats_Extraction pipeline generates descriptive statistics for the cleaned ACT datasets. The results support data quality checks and help describe the data used for analysis.

The pipeline:

1. Calculates statistics for individual messages.
2. Calculates statistics for collapsed messages.
3. Calculates statistics for conversations.
4. Writes the results to a single JSON report and rebuilds the combined pipeline log.

---

## Input Data

### Cleaned Datasets

The pipeline expects three Parquet files under `Data/Clean_Combine/`.

| Dataset | File |
| --- | --- |
| Individual messages | `message_data.parquet` |
| Consecutive messages from the same sender | `collapsed_messages_data.parquet` |
| One row per conversation | `conversation_data.parquet` |

To use a different input directory, update `INPUT_DIR_BASE` in `data_stats_extraction_main.py`.

---

## Pipeline Steps

### 1. Message Statistics

Implemented by `data_investigation_messages()` in `Functions/data_investigation.py`.

The message statistics step:

- Counts messages and conversations.
- Calculates character and word-count statistics for all, incoming, and outgoing messages.
- Summarises the number of messages per conversation, including incoming and outgoing counts.

### 2. Collapsed Message Statistics

Implemented by `data_investigation_collapsed_messages()` in `Functions/data_investigation.py`.

The collapsed message statistics step:

- Counts collapsed messages and conversations.
- Calculates character and word-count statistics for collapsed messages.
- Summarises the number of collapsed messages per conversation.

### 3. Conversation Statistics

Implemented by `data_investigation_conversations()` in `Functions/data_investigation.py`.

The conversation statistics step:

- Counts conversations.
- Calculates conversation-level character and word-count statistics.
- Calculates conversation duration from `msg_created_on` and `last_contact`.

Numeric summaries include the average, median, minimum, and maximum. Each dataset also has distributions for age group, gender, platform, time of day, season, contact topics, and the number of contact topics per row. A row can contribute to multiple contact-topic categories, so the topic percentages can add up to more than 100%.

---

## Outputs

### Data

The pipeline writes a combined JSON report to:

```text
/work/RP_act/ACT/Data/Data_Stats_Extraction/data_stats.json
```

The report contains separate sections for individual messages, collapsed messages, and conversations. Each step updates its own section as it completes.

To use a different output path, update `OUTPUT_DIR_DATA_STATS` in `data_stats_extraction_main.py`.

### Logs

The pipeline writes these logs to `Pipelines/Data_Stats_Extraction/Logs/`.

| Log | Contents |
| --- | --- |
| `messages.log` | Individual message statistics and distributions |
| `collapsed_messages.log` | Collapsed message statistics and distributions |
| `conversations.log` | Conversation statistics, durations, and distributions |
| `full_data_stats_extraction_pipeline.log` | Combined log rebuilt from the three step logs |

---

## Running the Pipeline

Run from the ACT project root with Python 3.12 or later:

```bash
uv run python -m Pipelines.Data_Stats_Extraction.data_stats_extraction_main
```