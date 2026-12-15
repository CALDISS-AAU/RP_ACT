# Clean_Combine Pipeline README

## Purpose

The Clean_Combine pipeline prepares ACT conversation data for downstream analysis.

The pipeline:

1. Inspects the raw conversation datasets.
2. Combines, cleans, and standardises the message data.
3. Generates datasets at the message, collapsed-message, and conversation levels.
4. Adds derived variables and contact metadata to each dataset.
5. Exports six Parquet files and logs the processing steps.

---

## Input Data

### Conversations

Raw conversation datasets are expected as semicolon-delimited CSV files under:

```text
/work/RP_act/ACT/Data/raw/samtaler/
```

### Contact Reasons

Contact reason datasets are expected as semicolon-delimited CSV files under:

```text
/work/RP_act/ACT/Data/raw/emner/
```

The pipeline searches both directories recursively. To use different locations, update `INPUT_DIR_CONVERSATIONS` and `INPUT_DIR_CONTACT_REASONS` in `clean_combine_main.py`.

---

## Pipeline Steps

### 1. Data Inspection

Implemented in `Functions/data_inspection.py`.

The inspection step:

- Opens the raw conversation CSV files and logs import warnings.
- Reports message and conversation counts.
- Logs example values and checks column and value types.
- Produces a summary across the input files.

### 2. Data Cleaning and Combination

Implemented in `Functions/raw_data_clean_and_combine.py`.

The cleaning step:

- Combines the raw conversation CSV files.
- Removes messages with missing or blank text.
- Keeps counselling conversations for requesters aged 10–17.
- Standardises sender flags and timestamps.
- Inspects the cleaned data and exports an intermediate message-level Parquet file.

### 3. Working Dataset Generation and Variable Creation

Implemented in `Functions/generate_working_datasets.py` and `Functions/add_variables.py`.

The pipeline creates three representations of the cleaned data:

- **Messages** keep one row per message.
- **Collapsed messages** join consecutive messages from the same sender with a space.
- **Conversations** join message text into one row per conversation.

Each representation is exported with and without advisor messages. The versions without advisor messages retain incoming text only. Before export, the pipeline adds age group, gender, time of day, season, and text-length features, then joins contact reasons and topics by `conversation_code`.

---

## Outputs

### Data

The intermediate cleaned message dataset is written to:

```text
Pipelines/Clean_Combine/Data/message_data.parquet
```

The six final datasets are written to `/work/RP_act/ACT/Data/Clean_Combine/` by default.

| Data level | With advisor messages | Without advisor messages |
| --- | --- | --- |
| Messages | `message_data.parquet` | `message_data_without_advisors.parquet` |
| Collapsed messages | `collapsed_messages_data.parquet` | `collapsed_messages_data_without_advisors.parquet` |
| Conversations | `conversation_data.parquet` | `conversation_data_without_advisors.parquet` |

To use a different output directory, update `OUTPUT_DIR_FOLDER` in `clean_combine_main.py`. Keep the trailing slash because the pipeline appends filenames directly to the configured path.

### Logs

The pipeline writes these logs to `Pipelines/Clean_Combine/Logs/`.

| Log | Contents |
| --- | --- |
| `inspection_of_raw_data.log` | Raw data inspection and import warnings |
| `clean_and_combine_raw_data.log` | Cleaning filters and type conversions |
| `clean_and_combine_raw_data_evaluation.log` | Inspection of the cleaned data |
| `generate_working_datasets.log` | Dataset generation, variable creation, and validation previews |
| `full_clean_combine_pipeline.log` | Combined log rebuilt from the four step logs |

Validation previews can include conversation text and identifiers.

---

## Running the Pipeline

Run from the ACT project root with Python 3.12 or later:

```bash
uv run python -m Pipelines.Clean_Combine.clean_combine_main
```