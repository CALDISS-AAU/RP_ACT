
import re
import json
import pandas as pd
from pathlib import Path
from striprtf.striprtf import rtf_to_text
from collections import Counter


def clean_text(text):
    """Replace invalid Unicode surrogate characters and normalize whitespace in a text passage."""
    # Remove invalid Unicode surrogate characters
    text = text.encode("utf-8", errors="replace").decode("utf-8")

    # Normalize whitespace
    return " ".join(text.split())


def extract_sentences(rtf_files, mapping_path):
    """Extract, clean, map, and validate reference passages from RTF files using a conversation code mapping."""
    mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    rows = []
    processed_conversations = []

    for file in rtf_files:
        text = rtf_to_text(
            Path(file).read_text(encoding="utf-8", errors="ignore")
        )

        # Count conversation and reference headers
        all_headers = re.findall(
            r"<Files[\\/]+[^>]+>",
            text,
            flags=re.I
        )

        all_references = re.findall(
            r"(?im)^[ \t]*Reference[ \t]+\d+\b",
            text
        )

        # Split into conversation blocks
        blocks = re.split(
            r"<Files[\\/]+([^\\/>]+)[\\/]+(conversation_\d+(?:\s*\(\d+\))?)>[^\n]*",
            text,
            flags=re.I
        )[1:]

        print(f"\nFILE: {Path(file).name}")
        print(f"Conversation headers: {len(all_headers)}")
        print(f"Conversations parsed: {len(blocks) // 3}")
        print(f"Reference headers: {len(all_references)}")

        # Verify that all conversation headers were parsed
        if len(all_headers) != len(blocks) // 3:
            raise ValueError(
                f"Conversation header mismatch in {Path(file).name}"
            )

        # Each block contains group, conversation and content
        for group, conversation, content in zip(
            blocks[::3], blocks[1::3], blocks[2::3]
        ):
            group_normalized = " ".join(group.lower().split())

            # Resolve gender and age group
            if group_normalized == "other":
                gender = "other"
                age = "unknown"
                samtale_id = None

            else:
                matches = [
                    (gender, age)
                    for gender, ages in mapping.items()
                    for age in ages
                    if group_normalized == f"{age} {gender}"
                    or group_normalized == f"{gender} {age}"
                ]

                if len(matches) != 1:
                    raise ValueError(
                        f"Unrecognized group: {group!r}"
                    )

                gender, age = matches[0]

            # Remove optional (2), (3), etc. for JSON lookup
            base_conversation = re.sub(
                r"\s*\(\d+\)$", "", conversation
            )
            
            if gender != "other":
                samtale_id = mapping[gender][age][base_conversation]

            # Preserve suffix in internal ID
            internal_id = (
                f"{gender}_{age.replace(' ', '')}_"
                f"{conversation.removeprefix('conversation_')}"
            )

            processed_conversations.append(internal_id)
            if internal_id == "male_preteen_001":
                print(
                f"DUPLICATE CHECK: "
                f"file={Path(file).name}, "
                f"group={group!r}, "
                f"conversation={conversation!r}, "
                f"samtaleID={samtale_id}")

            # Split into individual references
            references = re.split(
                r"(?im)^[ \t]*Reference[ \t]+\d+\b[^\n]*",
                content
            )[1:]

            # Check reference count
            expected_refs = len(re.findall(
                r"(?im)^[ \t]*Reference[ \t]+\d+\b",
                content
            ))

            if expected_refs != len(references):
                print(
                    f"REFERENCE MISMATCH: {group}/{conversation} "
                    f"expected={expected_refs}, "
                    f"extracted={len(references)}"
                )

            # Check for missing or empty references
            if not references:
                print(f"NO REFERENCES: {group}/{conversation}")
                print(f"Content: {repr(content[:200])}")

            for sentence in references:
                sentence = clean_text(sentence)

                if not sentence:
                    print(f"EMPTY REFERENCE: {group}/{conversation}")
                    continue

                rows.append({
                    "internal id": internal_id,
                    "text": sentence,
                    "samtaleID": samtale_id
                })

    if not rows:
        raise ValueError("No sentences extracted. Check RTF formatting.")

    df = pd.DataFrame(
        rows,
        columns=["internal id", "text", "samtaleID"]
    )

    # Final validation
    counts = Counter(processed_conversations)

    print("\nEXTRACTION SUMMARY")
    print("Conversation headers processed:", len(processed_conversations))
    print("Total references extracted:", len(df))
    print("Unique conversations:", df["internal id"].nunique())
    print("Missing samtaleIDs:", df["samtaleID"].isna().sum())

    print("\nDuplicate internal IDs:")
    duplicates = {
        internal_id: count
        for internal_id, count in counts.items()
        if count > 1
    }

    if duplicates:
        for internal_id, count in duplicates.items():
            print(f"{internal_id}: {count} occurrences")
    else:
        print("None")

    print("\nConversations without extracted references:")
    missing = set(processed_conversations) - set(df["internal id"])
    print(missing if missing else "None")

    return df