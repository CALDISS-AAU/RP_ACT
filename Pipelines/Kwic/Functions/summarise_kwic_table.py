"""Summarise the most frequent context words for each KWIC keyword."""

## IMPORTS ##
import json
import logging
from collections import Counter
from pathlib import Path

import polars as pl

KeywordSummary = dict[str, dict[str, int]]
ContextSummary = dict[str, KeywordSummary]
SummaryLeaf = ContextSummary | KeywordSummary
StratifiedSummary = dict[str, KeywordSummary | dict[str, dict[str, KeywordSummary]]]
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
    keyword_category: str,
    topic_keywords: list[str] | None = None,
) -> KeywordSummary:
    """Count and rank context words for one group of KWIC rows."""
    # Generate context counters.
    counters = ___generate_context_counters(
        kwic_table=group,
        logger=logger,
    )

    # Summarise context counters.
    summary = ___summarise_context_counters(
        counters=counters,
        top_m=top_m,
        logger=logger,
    )

    keyword_summary = summary.get(keyword_category, {})

    if topic_keywords is None:
        return keyword_summary

    result: KeywordSummary = {}

    for keyword in topic_keywords:
        result[keyword] = keyword_summary.get(keyword, {})

    return result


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
    keyword_category: str,
    topic_keywords: list[str] | None = None,
) -> StratifiedSummary:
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

    topic_rows = kwic_table.filter(pl.col("Category") == keyword_category)

    if topic_keywords is not None:
        topic_rows = topic_rows.filter(pl.col("Keyword").is_in(topic_keywords))

    groups_by_gender = __group_kwic_rows(
        kwic_table=topic_rows,
        first_column="gender",
        first_values=genders,
        second_column="age_group",
        second_values=age_groups,
        aggregate_label="All ages",
    )
    groups_by_age = __group_kwic_rows(
        kwic_table=topic_rows,
        first_column="age_group",
        first_values=age_groups,
        second_column="gender",
        second_values=genders,
        aggregate_label="All genders",
    )

    summary: StratifiedSummary = {
        "All": __summarise_kwic_group(
            group=topic_rows,
            top_m=top_m,
            logger=logger,
            keyword_category=keyword_category,
            topic_keywords=topic_keywords,
        )
    }

    for branch_label, branch_groups in (
        ("Gender", groups_by_gender),
        ("Age group", groups_by_age),
    ):
        branch_summary: dict[str, dict[str, KeywordSummary]] = {}

        for outer_label, groups in branch_groups.items():
            group_summary: dict[str, KeywordSummary] = {}

            for inner_label, rows in groups.items():
                group_summary[inner_label] = __summarise_kwic_group(
                    group=rows,
                    top_m=top_m,
                    logger=logger,
                    keyword_category=keyword_category,
                    topic_keywords=topic_keywords,
                )

            branch_summary[outer_label] = group_summary

        summary[branch_label] = branch_summary

    return summary
## _______________ ##

## MAIN FUNCTIONALITY ##
def summarise_kwic_table(
    input_dir: str,
    output_dir: str,
    top_m: int,
    logger: logging.Logger,
    topics: dict[str, dict[str, list[str]]] | None = None,
    *,
    top_relevant_arenas: int,
    top_relevant_relations: int,
) -> None:
    """Summarise KWIC context words and save the result as JSON."""
    if top_m < 0:
        raise ValueError("top_m must be non-negative.")

    logger.info("Beginning KWIC context summary")

    # Read input data.
    kwic_table = pl.read_csv(input_dir, separator=";", infer_schema=False)
    logger.info("Read %s KWIC rows from %s", kwic_table.height, input_dir)

    summary: dict[str, dict[str, StratifiedSummary]] = {}

    # Build the regular summary from the ranked keywords.
    for category, keyword_category, top_n in (
        ("Relations", "relations", top_relevant_relations),
        ("Arenas", "arenas", top_relevant_arenas),
    ):
        summary[category] = {
            f"Top {top_n}": _stratify_kwic_table(
                kwic_table=kwic_table,
                top_m=top_m,
                logger=logger,
                keyword_category=keyword_category,
            )
        }

    # Build a separate stratified summary for each topic.
    if topics is not None:
        for category, category_topics in topics.items():
            category_summary = summary.setdefault(category, {})

            for topic_name, keywords in category_topics.items():
                topic_keywords = [keyword.casefold() for keyword in keywords]
                category_summary[topic_name] = _stratify_kwic_table(
                    kwic_table=kwic_table,
                    top_m=top_m,
                    logger=logger,
                    keyword_category="topic_keywords",
                    topic_keywords=topic_keywords,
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