# Data_Prep Pipeline README

## Purpose

The Data_Prep pipeline calculates text embeddings and prepares stratified training, validation, and test datasets for TSDAE modelling. The pipeline supports message-level, collapsed-message-level, and conversation-level datasets, including variants that exclude advisor messages.

The workflow consists of the following stages:

1. Identify available CUDA devices.
2. Calculate embeddings using the configured sentence embedding models and datasets.
3. Load the selected Parquet dataset and corresponding embeddings.
4. Associate embeddings with their original dataset rows.
5. Split the dataset into stratified training, validation, and test sets.
6. Optionally export the individual splits as Parquet files.
7. Convert the text columns into a Hugging Face DatasetDict.
8. Save the prepared DatasetDict and report split sizes.

---

## Input Data

### ACT Datasets

The pipeline uses Parquet datasets located in:

```text
/work/RP_act/ACT/Data/Clean_Combine/
```

The supplied dataset preparation runner, `run_prepper.sh`, configures the following datasets:

| Dataset | Prepared dataset name |
|---|---|
| `message_data.parquet` | `msg_seed_1849` |
| `message_data_without_advisors.parquet` | `msg_no_advisor_seed_1849` |
| `conversation_data.parquet` | `conversation_seed_1849` |
| `conversation_data_without_advisors.parquet` | `conversation_no_advisor_seed_1849` |
| `collapsed_messages_data.parquet` | `collapsed_seed_1849` |
| `collapsed_messages_data_without_advisors.parquet` | `collapsed_no_advisor_seed_1849` |

Dataset preparation requires the following columns:

| Column | Description |
|---|---|
| `msg_tekst` | Text used to construct the Hugging Face datasets. |
| `gender` | Gender category used for stratified splitting. |
| `age_group` | Age category used for stratified splitting. |

The input dataset is selected through the `--data-path` argument in `data_prep_main.py`.

Datasets used for embedding calculation are configured directly through the `data_path` arguments in `embeddings_main.py`.

### Sentence Embedding Models

The embedding calculation component uses the following configured models:

| Model path or identifier | Dataset |
|---|---|
| `/work/RP_act/ACT/Modelling/ACT-TSDAE-messages_WoA` | `message_data_without_advisors.parquet` |
| `/work/RP_act/ACT/Modelling/ACT-TSDAE-messages` | `message_data.parquet` |
| `/work/./RP_ACT/Pipelines/Tsdae_Model/modelling/ACT-TSDAE-Collapsed-v2` | `collapsed_messages_data_without_advisors.parquet` |
| `/work/./RP_ACT/Pipelines/Tsdae_Model/modelling/ACT-TSDAE-Collapsed-v2` | `collapsed_messages_data.parquet` |
| `BAAI/bge-m3` | `message_data_without_advisors.parquet` |

Models are selected through the `model_path` arguments passed to `calc_embeddings()` in `embeddings_main.py`.

All embedding calculation calls use a batch size of `16` and receive the list of available CUDA devices.

The four TSDAE model calls explicitly enable embedding normalization through `normalize_embeddings=True`.

The `BAAI/bge-m3` call explicitly permits non-local model loading through `local_files_only=False`. Its normalization setting is not explicitly configured.

### Embeddings

The dataset preparation helper, `_prepare_tsdae_data()`, is intended to load embeddings using `numpy.load()`.

The embeddings must correspond to the input dataset, with one embedding per dataset row in the same positional order.

The helper declares an `embeddings_path` parameter. However, the current dataset preparation entry point does not supply this parameter or expose an equivalent command-line argument.

No active embedding input path is established for dataset preparation.

### Dataset Preparation Configuration

The following command-line arguments are defined in `data_prep_main.py`:

| Argument | Default | Description |
|---|---|---|
| `--data-path` | Required | Path to the input Parquet dataset. |
| `--base-dir` | `/work/RP_act/ACT/Data/Tsdae_Train_Data` | Base directory for prepared datasets. |
| `--name` | `working_data` | Subdirectory identifying the prepared dataset version. |
| `--split-seed` | `1849` | Random seed used for stratified splitting. |
| `--save-split-parquet` | Disabled | Enable export of the individual data splits as Parquet files. |

The validation and test proportions are configured through the `val_size` and `test_size` parameters of `_split_data()`. Both default to `0.15`.

These proportions are not exposed as command-line arguments.

---

## Pipeline Steps

### 1. Identify Available CUDA Devices

**Source:** `embeddings_main.py`  
**Function:** `main()`

- Check whether CUDA is available using `torch.cuda.is_available()`.
- Raise a `RuntimeError` if CUDA is unavailable.
- Identify the number of available CUDA devices.
- Construct a list of device identifiers, such as `cuda:0` and `cuda:1`.
- Print the number of detected devices and the device list.

### 2. Calculate Embeddings

**Source:** `embeddings_main.py`  
**Functions:** `main()`, `calc_embeddings()` from `Shared_Functions/modelling_functions.py`

- Execute five embedding calculation calls in sequence using the configured model and dataset combinations.
- Pass all detected CUDA devices to each calculation call.
- Use a batch size of `16`.
- Enable embedding normalization explicitly for the four TSDAE model calls.
- Calculate additional embeddings using `BAAI/bge-m3`.
- Supply an output filename identifier for each calculation.

| Dataset | Filename identifier |
|---|---|
| `message_data_without_advisors.parquet` | `msg_lvl_WoA` |
| `message_data.parquet` | `msg_lvl_embeddings` |
| `collapsed_messages_data_without_advisors.parquet` | `collapsed_WoA_embeddings` |
| `collapsed_messages_data.parquet` | `collapsed_embeddings` |
| `message_data_without_advisors.parquet` | `bge_m3_msg_WoA` |

The internal embedding calculation and export behaviour is defined in the shared `calc_embeddings()` function.

### 3. Load the Dataset and Embeddings

**Source:** `Functions/data_func.py`  
**Function:** `_prepare_tsdae_data()`

- Determine the output directory from `base_dir` and `name`.
- Load the selected Parquet dataset into a Polars DataFrame.
- Load the corresponding embeddings using NumPy.
- Print the number of dataset rows and embeddings.
- Check that the number of embeddings matches the number of dataset rows.
- Associate embeddings with dataset rows through an `embedding` column.

The embedding loading and association steps represent the intended behaviour of the helper. The current entry point does not provide the required embedding path, and the embedding integration contains unresolved variable references.

### 4. Create Stratified Data Splits

**Source:** `Functions/data_func.py`  
**Function:** `_split_data()`

- Split the dataset into training and temporary evaluation sets.
- Divide the temporary evaluation set into validation and test sets.
- Stratify both splitting operations by `gender` and `age_group`.
- Enable random shuffling and use the configured seed for reproducibility.

The default target split proportions are:

| Split | Proportion |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Test | 15% |

The splitting operations use `split_into_train_eval()` from `polars_splitters`.

### 5. Optionally Export Parquet Splits

**Source:** `Functions/data_func.py`  
**Function:** `_split_data()`

- Export the training, validation, and test DataFrames when a `save_dir` is supplied.
- Write the individual splits to `train.parquet`, `val.parquet`, and `test.parquet`.
- Store the files in the `splits` subdirectory of the prepared dataset output directory.

This stage is enabled through the `--save-split-parquet` argument in `data_prep_main.py`.

### 6. Convert Splits to Hugging Face Datasets

**Source:** `Functions/data_func.py`  
**Functions:** `_create_hf_dataset()`, `_prepare_tsdae_data()`

- Extract the `msg_tekst` column from each split.
- Convert each text column into a Hugging Face Dataset using `Dataset.from_dict()`.
- Combine the resulting datasets into a DatasetDict with the keys `train`, `validation`, and `test`.

Only the configured text column is retained in the Hugging Face datasets. Demographic metadata and the `embedding` column are not included.

### 7. Save the Prepared Dataset and Report Split Sizes

**Source:** `Functions/data_func.py` and `data_prep_main.py`  
**Functions:** `_prepare_tsdae_data()`, `main()`

- Save the DatasetDict to the configured output directory using `save_to_disk()`.
- Return the prepared DatasetDict to the entry point.
- Print the number of examples in each dataset split.

---

## Outputs

### Data

#### Embeddings

The embedding calculation component passes the following filename identifiers to `calc_embeddings()`:

| Filename identifier | Model |
|---|---|
| `msg_lvl_WoA` | `ACT-TSDAE-messages_WoA` |
| `msg_lvl_embeddings` | `ACT-TSDAE-messages` |
| `collapsed_WoA_embeddings` | `ACT-TSDAE-Collapsed-v2` |
| `collapsed_embeddings` | `ACT-TSDAE-Collapsed-v2` |
| `bge_m3_msg_WoA` | `BAAI/bge-m3` |

The output directory and file extensions are not established in the supplied Data_Prep source.

#### Prepared Hugging Face Datasets

The default base output directory is:

```text
/work/RP_act/ACT/Data/Tsdae_Train_Data/
```

Each DatasetDict is saved to a subdirectory determined by the `--name` argument.

The supplied dataset preparation runner configures the following output directories:

| Output directory relative to the base directory | Dataset |
|---|---|
| `msg_seed_1849/` | Messages with advisors. |
| `msg_no_advisor_seed_1849/` | Messages without advisors. |
| `conversation_seed_1849/` | Conversations with advisors. |
| `conversation_no_advisor_seed_1849/` | Conversations without advisors. |
| `collapsed_seed_1849/` | Collapsed messages with advisors. |
| `collapsed_no_advisor_seed_1849/` | Collapsed messages without advisors. |

Each saved DatasetDict contains three dataset splits:

| Split | Retained column |
|---|---|
| `train` | `msg_tekst` |
| `validation` | `msg_tekst` |
| `test` | `msg_tekst` |

#### Optional Parquet Splits

When `--save-split-parquet` is supplied, the individual DataFrames are exported to:

```text
<base-dir>/<name>/splits/
```

| File | Description |
|---|---|
| `train.parquet` | Training DataFrame. |
| `val.parquet` | Validation DataFrame. |
| `test.parquet` | Test DataFrame. |

Unlike the Hugging Face datasets, the Parquet exports retain the columns present in the split DataFrames.

### Logs

The supplied Data_Prep scripts do not configure dedicated log files or assemble a combined pipeline log.

Progress and summary information is printed directly to the terminal, including:

- Number of available CUDA devices.
- CUDA device identifiers.
- Dataset and embedding row counts.
- Number of examples in each prepared dataset split.

Any additional logging performed by `calc_embeddings()` is determined by its shared implementation.

---

## Running the Pipeline

Run the scripts from the project root.

The supplied source establishes the following runtime requirements:

- Python 3.10 or later.
- `uv`.
- `torch`.
- `numpy`.
- `polars`.
- `polars_splitters`.
- `datasets`.
- Access to `Shared_Functions/modelling_functions.py`.
- Access to the configured datasets and embedding models.
- Corresponding embedding arrays for dataset preparation.
- Write access to the configured output directories.

Embedding calculation requires at least one available CUDA device. No CPU fallback is implemented in `embeddings_main.py`.

The `BAAI/bge-m3` model must be accessible through the local cache or non-local model loading permitted by its configuration.

### Embedding Calculation

Run all five configured embedding calculations using:

```sh
uv run python -m Pipelines.Data_Prep.embeddings_main
```

The embedding calculation runner can also be invoked using:

```sh
bash Pipelines/Data_Prep/run_embedding_calculator.sh
```

The runner uses an absolute path to `embeddings_main.py`.

Model paths, input datasets, batch sizes, device selection, and filename identifiers are configured directly in `embeddings_main.py`.

### Dataset Preparation

The dataset preparation entry point accepts command-line arguments for the input dataset, output directory, dataset name, split seed, and optional Parquet exports.

The supplied runner contains six dataset preparation commands using the split seed `1849`:

```sh
bash Pipelines/Data_Prep/run_prepper.sh
```

The current dataset preparation entry point does not supply the required `embeddings_path` parameter to `_prepare_tsdae_data()`. Consequently, the configured dataset preparation commands cannot complete successfully as supplied.

The configured command for preparing the message-level dataset is:

```sh
uv run python -m Pipelines.Data_Prep.data_prep_main \
    --data-path /work/RP_act/ACT/Data/Clean_Combine/message_data.parquet \
    --split-seed 1849 \
    --name msg_seed_1849
```