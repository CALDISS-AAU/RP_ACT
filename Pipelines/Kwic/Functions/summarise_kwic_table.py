"""Summarise the most frequent context words for each KWIC keyword."""

## IMPORTS ##
import json
import logging
from collections import Counter
from pathlib import Path

import polars as pl

ContextSummary = dict[str, dict[str, dict[str, int]]]
## _______ ##


## HELPER FUNCTIONS ##
def ___generate_context_counters(
    kwic_table: pl.DataFrame,
    logger: logging.Logger,
) -> dict[str, dict[str, Counter[str]]]:
    """Count every relevant word occurrence per category and keyword."""
    counters: dict[str, dict[str, Counter[str]]] = {}

    for row in kwic_table.iter_rows(named=True):
        category = row["Category"]
        keyword = row["Keyword"]

        if category not in counters:
            counters[category] = {}

        if keyword not in counters[category]:
            counters[category][keyword] = Counter()

        relevant_words = json.loads(row["relevant_words"])
        counters[category][keyword].update(
            word for word in relevant_words if word != keyword
        )

    logger.info("Generated counters from %s KWIC rows", kwic_table.height)

    return counters


def ___summarise_context_counters(
    counters: dict[str, dict[str, Counter[str]]],
    top_m: int,
    logger: logging.Logger,
) -> ContextSummary:
    """Select the top m context words per category and keyword."""
    summary: ContextSummary = {}

    for category, keywords in counters.items():
        summary[category] = {}

        for keyword, counter in keywords.items():
            summary[category][keyword] = dict(counter.most_common(top_m))

    logger.info(
        "Summarised context words for %s category-keyword combinations",
        sum(len(keywords) for keywords in summary.values()),
    )

    return summary


def __summarise_kwic_group(
    group: pl.DataFrame,
    top_m: int,
    logger: logging.Logger,
) -> ContextSummary:
    """Count and rank context words for one group of KWIC rows."""
    # Generate context counters.
    counters = ___generate_context_counters(
        kwic_table=group,
        logger=logger,
    )

    # Summarise context counters.
    return ___summarise_context_counters(
        counters=counters,
        top_m=top_m,
        logger=logger,
    )


def __group_kwic_rows(
    kwic_table: pl.DataFrame,
    first_column: str,
    first_values: list[str],
    second_column: str,
    second_values: list[str],
    aggregate_label: str,
) -> dict[str, dict[str, pl.DataFrame]]:
    """Group KWIC rows using the supplied values in the given order."""
    groups: dict[str, dict[str, pl.DataFrame]] = {}

    for first_value in first_values:
        first_rows = kwic_table.filter(pl.col(first_column) == first_value)
        groups[first_value] = {aggregate_label: first_rows}

        for second_value in second_values:
            groups[first_value][second_value] = first_rows.filter(
                pl.col(second_column) == second_value
            )

    return groups


def _stratify_kwic_table(
    kwic_table: pl.DataFrame,
    top_m: int,
    logger: logging.Logger,
) -> dict[str, ContextSummary | dict[str, dict[str, ContextSummary]]]:
    """Build overall, gender, age-group, and combined summaries."""
    genders = (
        kwic_table.get_column("gender")
        .drop_nulls()
        .unique(maintain_order=True)
        .to_list()
    )
    age_groups = (
        kwic_table.get_column("age_group")
        .drop_nulls()
        .unique(maintain_order=True)
        .to_list()
    )

    groups_by_gender = __group_kwic_rows(
        kwic_table=kwic_table,
        first_column="gender",
        first_values=genders,
        second_column="age_group",
        second_values=age_groups,
        aggregate_label="All ages",
    )
    groups_by_age = __group_kwic_rows(
        kwic_table=kwic_table,
        first_column="age_group",
        first_values=age_groups,
        second_column="gender",
        second_values=genders,
        aggregate_label="All genders",
    )

    summary: dict[str, ContextSummary | dict[str, ContextSummary]] = {
        "All": __summarise_kwic_group(kwic_table, top_m, logger)
    }

    for branch_label, branch_groups in (
        ("Gender", groups_by_gender),
        ("Age group", groups_by_age),
    ):
        branch_summary: dict[str, dict[str, ContextSummary]] = {}

        for outer_label, groups in branch_groups.items():
            branch_summary[outer_label] = {
                inner_label: __summarise_kwic_group(rows, top_m, logger)
                for inner_label, rows in groups.items()
            }

        summary[branch_label] = branch_summary

    return summary
## _______________ ##

## MAIN FUNCTIONALITY ##
def summarise_kwic_table(
    input_dir: str,
    output_dir: str,
    top_m: int,
    logger: logging.Logger,
) -> None:
    """Summarise KWIC context words and save the result as JSON."""
    if top_m < 0:
        raise ValueError("top_m must be non-negative.")

    logger.info("Beginning KWIC context summary")

    # Read input data.
    kwic_table = pl.read_csv(input_dir, separator=";", infer_schema=False)
    logger.info("Read %s KWIC rows from %s", kwic_table.height, input_dir)

    summary = _stratify_kwic_table(
        kwic_table=kwic_table,
        top_m=top_m,
        logger=logger,
    )

    # Save the summary.
    output_path = Path(output_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(
            summary,
            output_file,
            ensure_ascii=False,
            indent=4,
        )

    logger.info("Saved KWIC context summary to %s", output_path)
## ____________________ ##