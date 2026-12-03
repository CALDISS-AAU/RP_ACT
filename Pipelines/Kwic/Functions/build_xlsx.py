"""Build an Excel workbook from the KWIC summary."""

## IMPORTS ##
import csv
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Border, Font, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet
## _______ ##


## HELPER FUNCTIONS ##
def __capitalise_word(word: str) -> str:
    """Uppercase the first character and preserve the rest of the word."""
    return word[:1].upper() + word[1:]


def _read_ranked_keywords(input_dir: str, top_n: int) -> list[str]:
    """Read the selected keywords, including those with no KWIC matches."""
    keywords = []

    with Path(input_dir).open(encoding="utf-8-sig", newline="") as input_file:
        for row in csv.DictReader(input_file, delimiter=";"):
            rank = row["Total__rank"]

            if rank and float(rank) <= top_n:
                keywords.append(row["primary_word"])

    return keywords


def _add_dropdown(
    sheet: Worksheet,
    setup: Worksheet,
    row: int,
    label: str,
    choices: list[str],
    source_column: int,
) -> None:
    """Add a dropdown in column B using choices stored on Setup."""
    sheet[f"A{row}"] = label
    setup.cell(row=2, column=source_column, value=label)

    if not choices:
        return

    for source_row, choice in enumerate(choices, start=3):
        setup.cell(row=source_row, column=source_column, value=choice)

    column = get_column_letter(source_column)
    source_range = f"Setup!${column}$3:${column}${len(choices) + 2}"
    dropdown = DataValidation(
        type="list",
        formula1=f'INDIRECT("{source_range}")',
        showErrorMessage=True,
    )
    sheet.add_data_validation(dropdown)
    dropdown.add(f"B{row}")

    sheet[f"B{row}"] = choices[0]


def _add_keyword_list(
    sheet: Worksheet,
    setup: Worksheet,
    keywords_by_topic: dict[str, dict[str, bool]],
    source_column: int,
    keyword_label: str,
) -> int:
    """Show the selected topic's keywords and colour unmatched words red."""
    sheet["A5"] = keyword_label
    source_row = 2
    max_keywords = 0

    # Store each keyword and its match status on Setup.
    for offset, heading in enumerate(("Topic and position", keyword_label, "Found")):
        setup.cell(row=2, column=source_column + offset, value=heading)

    for topic, keywords in keywords_by_topic.items():
        max_keywords = max(max_keywords, len(keywords))

        for position, (keyword, found) in enumerate(keywords.items(), start=1):
            source_row += 1
            setup.cell(row=source_row, column=source_column, value=f"{topic}|{position}")
            setup.cell(
                row=source_row,
                column=source_column + 1,
                value=__capitalise_word(keyword),
            )
            setup.cell(row=source_row, column=source_column + 2, value=int(found))

    if max_keywords == 0:
        return 0

    left = get_column_letter(source_column)
    right = get_column_letter(source_column + 2)
    lookup_range = f"Setup!${left}$3:${right}${source_row}"
    last_row = 5 + max_keywords

    # Look up the keyword at each position for the selected topic in B3.
    for row in range(6, last_row + 1):
        lookup_key = f'$B$3&"|"&ROWS($A$6:A{row})'
        sheet[f"A{row}"] = (
            f'=IFERROR(VLOOKUP({lookup_key},{lookup_range},2,FALSE),"")'
        )

    # Excel adjusts A6 to the current row when it applies this rule.
    lookup_key = '$B$3&"|"&ROWS($A$6:A6)'
    unmatched = FormulaRule(
        formula=[
            f'AND($A6<>"",IFERROR(VLOOKUP({lookup_key},'
            f'INDIRECT("{lookup_range}"),3,FALSE)=0,FALSE))'
        ],
        font=Font(color="FFFF0000"),
    )
    sheet.conditional_formatting.add(f"A6:A{last_row}", unmatched)

    return max_keywords


def __add_keyword_block_border(
    sheet: Worksheet,
    rows: tuple[int, int],
    columns: tuple[str, str, str],
    keyword_header: str,
) -> None:
    """Outline the block while its keyword header is populated."""
    first_row, last_row = rows
    left, middle, right = columns
    side = Side(style="thin", color="FF808080")
    edges = (
        (f"{left}{first_row}", Border(top=side, left=side)),
        (f"{middle}{first_row}", Border(top=side)),
        (f"{right}{first_row}", Border(top=side, right=side)),
        (f"{left}{first_row + 1}:{left}{last_row - 1}", Border(left=side)),
        (f"{right}{first_row + 1}:{right}{last_row - 1}", Border(right=side)),
        (f"{left}{last_row}", Border(bottom=side, left=side)),
        (f"{middle}{last_row}", Border(bottom=side)),
        (f"{right}{last_row}", Border(bottom=side, right=side)),
    )

    for cell_range, border in edges:
        rule = FormulaRule(formula=[f'{keyword_header}<>""'], border=border)
        sheet.conditional_formatting.add(cell_range, rule)


def _add_keyword_blocks(
    sheet: Worksheet,
    setup: Worksheet,
    category_topics: dict,
    keyword_count: int,
    source_column: int,
    labels: dict[str, str],
) -> None:
    """Show up to ten ranked context words for each visible keyword."""
    count_label = labels.get("Count", "Count")
    for offset, heading in enumerate(("Context lookup key", "Context word", count_label)):
        setup.cell(row=2, column=source_column + offset, value=heading)

    if keyword_count == 0:
        return

    source_row = 2

    # Store context words and counts for every dropdown combination.
    for topic, topic_summary in category_topics.items():
        groups = {("All genders", "All ages"): topic_summary["All"]}

        for gender, age_groups in topic_summary["Gender"].items():
            for age_group, keyword_summary in age_groups.items():
                groups[gender, age_group] = keyword_summary

        for age_group, genders in topic_summary["Age group"].items():
            groups["All genders", age_group] = genders["All genders"]

        for (gender, age_group), keyword_summary in groups.items():
            gender_label = labels.get(gender, gender)
            age_label = labels.get(age_group, age_group)

            for keyword, context_words in keyword_summary.items():
                keyword_label = __capitalise_word(keyword)
                for rank, (word, count) in enumerate(context_words.items(), start=1):
                    if rank > 10:
                        break

                    source_row += 1
                    key = f"{topic}|{gender_label}|{age_label}|{keyword_label}|{rank}"
                    setup.cell(row=source_row, column=source_column, value=key)
                    setup.cell(
                        row=source_row,
                        column=source_column + 1,
                        value=__capitalise_word(word),
                    )
                    setup.cell(row=source_row, column=source_column + 2, value=count)

    left = get_column_letter(source_column)
    right = get_column_letter(source_column + 2)
    lookup_range = f"Setup!${left}$3:${right}${max(source_row, 3)}"
    blocks_per_line = 7
    first_block_column = 4
    count_text = count_label.replace('"', '""')

    # Each block uses 11 rows and 3 columns, with one blank row and column.
    for slot in range(keyword_count):
        line, position = divmod(slot, blocks_per_line)
        keyword_row = 6 + slot
        header_row = 5 + line * 12
        block_column = first_block_column + position * 4

        rank_column = get_column_letter(block_column)
        word_column = get_column_letter(block_column + 1)
        count_column = get_column_letter(block_column + 2)
        keyword_header = f"${word_column}${header_row}"

        sheet[f"{word_column}{header_row}"] = f'=IF($A{keyword_row}="","",$A{keyword_row})'
        sheet[f"{word_column}{header_row}"].font = Font(bold=True, size=13)

        sheet[f"{count_column}{header_row}"] = f'=IF({keyword_header}="","","{count_text}")'
        sheet[f"{count_column}{header_row}"].font = Font(bold=True)

        for rank in range(1, 11):
            row = header_row + rank
            rank_cell = f"{rank_column}{row}"
            sheet[rank_cell] = f'=IF({keyword_header}="","",{rank})'

            lookup_key = (
                f'$B$3&"|"&$B$1&"|"&$B$2&"|"&{keyword_header}&"|"&{rank_cell}'
            )
            sheet[f"{word_column}{row}"] = (
                f'=IFERROR(VLOOKUP({lookup_key},{lookup_range},2,FALSE),"")'
            )
            sheet[f"{count_column}{row}"] = (
                f'=IFERROR(VLOOKUP({lookup_key},{lookup_range},3,FALSE),"")'
            )

        __add_keyword_block_border(
            sheet,
            rows=(header_row, header_row + 10),
            columns=(rank_column, word_column, count_column),
            keyword_header=keyword_header,
        )

    for position in range(min(keyword_count, blocks_per_line)):
        block_column = first_block_column + position * 4

        for offset, width in enumerate((3, 18, 10, 2)):
            column = get_column_letter(block_column + offset)
            sheet.column_dimensions[column].width = width
## _______________ ##


## MAIN FUNCTIONALITY ##
def build_xlsx(
    input_dir: str,
    output_dir: str,
    input_dir_kwic_table: str,
    ranked_inputs: dict[str, tuple[str, int]],
    labels: dict[str, str] | None = None,
) -> None:
    """Create one worksheet per category and a hidden Setup worksheet."""
    if labels is None:
        labels = {}

    with Path(input_dir).open(encoding="utf-8") as input_file:
        summary = json.load(input_file)

    if not summary:
        raise ValueError("The KWIC summary contains no categories.")

    # Record which keywords actually produced a KWIC row.
    found_keywords: set[tuple[str, str]] = set()

    with Path(input_dir_kwic_table).open(
        encoding="utf-8-sig",
        newline="",
    ) as input_file:
        for row in csv.DictReader(input_file, delimiter=";"):
            found_keywords.add((row["Category"], row["Keyword"]))

    workbook = Workbook()
    setup = workbook["Sheet"]
    setup.title = "Setup"

    for category_index, (category, category_topics) in enumerate(summary.items()):
        category_label = labels.get(category, category)
        sheet = workbook.create_sheet(title=category_label)
        # Each category uses nine consecutive columns on Setup.
        source_column = 1 + category_index * 9
        setup.cell(row=1, column=source_column, value=category_label)

        # Every topic in the category has the same demographic labels.
        first_topic = next(iter(category_topics.values()), {})
        genders = ["All genders", *first_topic.get("Gender", {})]
        age_groups = ["All ages", *first_topic.get("Age group", {})]
        topics = list(category_topics)

        gender_labels = [labels.get(gender, gender) for gender in genders]
        age_labels = [labels.get(age, age) for age in age_groups]

        _add_dropdown(
            sheet, setup, 1, labels.get("Gender", "Gender"),
            gender_labels, source_column,
        )
        _add_dropdown(
            sheet, setup, 2, labels.get("Age group", "Age group"),
            age_labels, source_column + 1,
        )
        _add_dropdown(
            sheet, setup, 3, labels.get("Topic", "Topic"), topics, source_column + 2,
        )

        keywords_by_topic: dict[str, dict[str, bool]] = {}
        ranked_input = ranked_inputs.get(category)
        ranked_topic = None

        if ranked_input is not None:
            ranking_path, top_n = ranked_input
            ranked_topic = f"Top {top_n}"

        for topic, topic_summary in category_topics.items():
            if ranked_input is not None and topic == ranked_topic:
                keywords = _read_ranked_keywords(ranking_path, top_n)
                csv_category = category.casefold()
            else:
                keywords = list(topic_summary["All"])
                csv_category = "topic_keywords"

            keyword_status: dict[str, bool] = {}

            for keyword in keywords:
                keyword_status[keyword] = (csv_category, keyword) in found_keywords

            keywords_by_topic[topic] = keyword_status

        keyword_count = _add_keyword_list(
            sheet, setup, keywords_by_topic, source_column + 3,
            labels.get("Keyword", "Keyword"),
        )
        _add_keyword_blocks(
            sheet, setup, category_topics, keyword_count, source_column + 6, labels
        )

        sheet.column_dimensions["A"].width = 15
        sheet.column_dimensions["B"].width = 20
        sheet.column_dimensions["C"].width = 2

    setup.sheet_state = "hidden"
    workbook.active = 1

    output_path = Path(output_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)
## ____________________ ##
