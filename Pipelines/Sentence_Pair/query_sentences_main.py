print("SCRIPT LOADED", __file__, flush=True)

from Functions.extract_seed_sentence import extract_sentences

def main():
    """
    Extract and export seed sentences from manually selected conversation references.
    Load the RTF files and conversation code mapping, parse conversation
    blocks, resolve conversation identifiers, and extract and clean
    individual reference passages. Summarize extraction results, inspect
    missing mappings and duplicate passages, and export the extracted
    seed sentences and conversation identifiers to an Excel workbook.
    """

    print("Python is running!")

    df = extract_sentences(
        rtf_files=["/work/RP_act/ACT/Data/sentence-pairs/raw/Valg til CALDISS_PF_EF.rtf", "/work/RP_act/ACT/Data/sentence-pairs/raw/Valg til CALDISS_PM_EM_TM_O_TF.rtf"],
        mapping_path="/work/RP_act/ACT/Output/Conversation_Extraction/Stratified_Conversations/conversation_code_mapping.json"
    )
    print("Extraction finished!")
    print(df.shape)

    print("\nReferences per conversation:")
    print(df.groupby("internal id").size().describe())

    print("\nMissing mappings:")
    print(
        df.loc[df["samtaleID"].isna(), "internal id"]
        .value_counts()
    )

    print("\nConversations with multiple references:")
    print(
    df["internal id"]
    .value_counts()
    .head(10))

    duplicate = df[df["internal id"] == "male_preteen_001"]

    print(duplicate[["internal id", "text", "samtaleID"]].to_string(index=False))

    print(
        "Duplicate passages:",
        duplicate.duplicated(subset=["text"]).sum()
    )


    df.to_excel("/work/RP_act/ACT/Data/sentence-pairs/queries/sentences.xlsx", index=False)

if __name__ == "__main__":
    print("MAIN CALLED", flush=True)
    main()