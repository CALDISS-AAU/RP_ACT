"""Main script for the Kwic pipeline.

To run this script, use the following command from the project root:
    uv run python -m Pipelines.Kwic.kwic_main
"""

## IMPORTS ##
from datetime import datetime 
# Internal
from Shared_Functions.logger_functionality import *
from .Functions.generate_kwic_table import generate_kwic_table
from .Functions.summarise_kwic_table import summarise_kwic_table
from .Functions.build_xlsx import build_xlsx
## _______ ##


## STATIC VARIABLES ##
# Directories - input
INPUT_DIR_MESSAGES_DATA = "./Data/Clean_Combine/message_data_without_advisors.parquet"
INPUT_DIR_ARENAS = "./Data/Derive_Relations_And_Arenas/arenas_comparison.csv"
INPUT_DIR_RELATIONS = "./Data/Derive_Relations_And_Arenas/relations_comparison.csv"

# Directories - internal output
# OUTPUT_DIR_AAA = "Pipelines/Kwic/Data/xxx.zzz"

# Directories - global output
OUTPUT_DIR_KWIC_TABLE_MESSAGES = "Pipelines/Kwic/Data/Full_Sentence/kwic_table_msgs.csv"
OUTPUT_DIR_KWIC_SUMMARY_MESSAGES = "Pipelines/Kwic/Data/Full_Sentence/kwic_summary_msgs.json"
OUTPUT_DIR_KWIC_EXCEL = "/work/RP_act/ACT/Output/Kwic/keywords_in_context.xlsx"

# Directories - logs
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")
# OUTPUT_DIR_LOG_FULL_PIPELINE = "./Pipelines/Kwic/Logs/full_pipeline.log"
OUTPUT_DIR_LOG_1M = f"./Pipelines/Kwic/Logs/generate_kwic_table_msgs_{RUN_TIMESTAMP}.log"
OUTPUT_DIR_LOG_2M = f"./Pipelines/Kwic/Logs/summarise_kwic_table_msgs_{RUN_TIMESTAMP}.log"
# OUTPUT_DIR_LOG_2 = "./Pipelines/Kwic/Logs/example_2.log"

# Other
TOP_RELEVANT_ARENAS = 20
TOP_RELEVANT_RELATIONS = 20

TOP_RELEVANT_WORDS = 10

# Relevant-word filtering
RELEVANT_POS = {"NOUN", "ADJ", "VERB"}
EXCLUDE_STOPWORDS = True
ONLY_ALPHABETIC = True

# Topic mapping
topics = {
    "Relations": {
        "Familie": [
            "mor",
            "forælder",
            "far",
            "familie"
        ],
        "Søskende": [
            "søster",
            "bror",
            "lillebror",
            "storebror",
            "lillesøster",
            "storesøster",
            "søskende",
            "familie"
        ],
        "Venner": [
            "ven",
            "veninde",
            "veninder",
            "uven",
            "klassekammarat",
        ],
        "Venner udviddet": [
            "ven",
            "veninde",
            "veninder",
            "uven",
            "klassekammarat",
            "pige",
            "dreng"
        ],
        "Kærester": [
            "kæreste",
            "kærester",
            "ekskæreste"
        ],
        "Skole": [
            "lærer",
            "pædagog",
            "klasselærer"
        ],
        "Systemet": [
            "læge",
            "psykolog",
            "rådgiver",
            "bisidder",
            "kontaktperson",
            "sagsbehandler",
            "plejefamilie",
            "psykiater"
        ]
    },
    "Arenas": {
        "Skole": [
            "skole",
            "klasse",
            "efterskole",
            "gymnasium",
            "folkeskole",
            "parallelklasse",
            "skolen",
            "friskole",
            "privatskole"
        ],
        "Hjem": [
            "værelse",
            "hus",
            "hjem",
            "lejlighed",
            "stue",
            "køkken",
            "sommerhus",
            "bolig",
            "hjemme"
        ],
        "Hjem udviddet": [
            "værelse",
            "vej",
            "hus",
            "hjem",
            "lejlighed",
            "stue",
            "køkken",
            "sommerhus",
            "bolig",
            "hjemme"
        ],
        "Systemet": [
            "kommune",
            "institution",
            "psykiatri",
            "opholdssted",
            "hospital",
            "bosted",
            "afdeling",
            "sygehus",
            "kommunen",
            "ambulance",
            "skadestue",
            "børnehjem",
            "psykiatrien",
            "familieretshus",
            "krisecenter",
            "fængsel"
        ],
        "Online": [
            "tiktok",
            "snapchat",
            "instagram",
            "youtube",
            "facebook",
            "tiktoks",
            "roblox"
        ],
        "Hjælp": [
            "børnetelefon",
            "børnetelefonen",
            "børnnetelefone",
            "headspace",
            "livslinje"
        ],
        "Fritid": [
            "klub"
        ]
    }
}

topics["Relations and arenas"] = {
    "Hjemmeliv": (
        topics["Relations"]["Familie"] + 
        topics["Relations"]["Søskende"] + 
        topics["Arenas"]["Hjem"]
    ),
    "Hjemmeliv udviddet": (
        topics["Relations"]["Familie"] + 
        topics["Relations"]["Søskende"] + 
        topics["Arenas"]["Hjem udviddet"]
    ),
    "Skoleliv socialt": (
        topics["Relations"]["Venner"] + 
        topics["Arenas"]["Skole"]
    ),
    "Skoleliv socialt udviddet": (
        topics["Relations"]["Venner udviddet"] + 
        topics["Arenas"]["Skole"]
    ),
    "Skoleliv fagligt": (
        topics["Relations"]["Skole"] + 
        topics["Arenas"]["Skole"]
    ),
    "Systemet": (
        topics["Relations"]["Systemet"] + 
        topics["Arenas"]["Systemet"]
    )
}

# Excel display labels
KWIC_EXCEL_LABELS = {
    "Relations": "Relationer",
    "Arenas": "Arenaer",
    "Relations and arenas": "Relationer og Arenaer",
    "Gender": "Køn",
    "All genders": "Alle køn",
    "female": "Piger",
    "male": "Drenge",
    "other": "Andre",
    "Age group": "Aldersgruppe",
    "All ages": "Alle aldre",
    "early teen": "Tidlig teenager (13-14år)",
    "pre teen": "Før teenager (10-12år)",
    "teen": "Teenager (15-17år)",
    "Topic": "Kategori",
    "Keyword": "Nøgleord",
    "Count": "Antal",
}
## _______________________ ##


## HELPER FUNCTIONS ##
## ________________ ##


## MAIN FUNCTION ##
def main() -> None:
    """Run the full Kwic pipeline."""
    logger_1M = setup_logger(
        output_dir_log=OUTPUT_DIR_LOG_1M,
        logger_name="kwic.step_1M",
    )

    logger_1M.info("In the beginning there was darkness.........")
    print("I have printed stuff!! Yay me!")

    # generate_kwic_table(
    #     input_dir_data=INPUT_DIR_MESSAGES_DATA,
    #     input_dir_arenas=INPUT_DIR_ARENAS,
    #     input_dir_relations=INPUT_DIR_RELATIONS,
    #     output_dir=OUTPUT_DIR_KWIC_TABLE_MESSAGES,
    #     top_relevant_arenas=TOP_RELEVANT_ARENAS,
    #     top_relevant_relations=TOP_RELEVANT_RELATIONS,
    #     relevant_pos=RELEVANT_POS,
    #     exclude_stopwords=EXCLUDE_STOPWORDS,
    #     only_alphabetic=ONLY_ALPHABETIC,
    #     logger=logger_1M,
    #     topic_keywords=topics
    # )

    logger_2M = setup_logger(
        output_dir_log=OUTPUT_DIR_LOG_2M,
        logger_name="kwic.step_2M",
    )

    # summarise_kwic_table(
    #     input_dir=OUTPUT_DIR_KWIC_TABLE_MESSAGES,
    #     output_dir=OUTPUT_DIR_KWIC_SUMMARY_MESSAGES,
    #     top_m=TOP_RELEVANT_WORDS,
    #     logger=logger_2M,
    #     topics=topics,
    #     top_relevant_arenas=TOP_RELEVANT_ARENAS,
    #     top_relevant_relations=TOP_RELEVANT_RELATIONS,
    # )

    build_xlsx(
        input_dir=OUTPUT_DIR_KWIC_SUMMARY_MESSAGES,
        output_dir=OUTPUT_DIR_KWIC_EXCEL,
        input_dir_kwic_table=OUTPUT_DIR_KWIC_TABLE_MESSAGES,
        ranked_inputs={
            "Relations": (INPUT_DIR_RELATIONS, TOP_RELEVANT_RELATIONS),
            "Arenas": (INPUT_DIR_ARENAS, TOP_RELEVANT_ARENAS),
        },
        labels=KWIC_EXCEL_LABELS,
    )


## CALL OF MAIN FUNCTION ##
if __name__ == "__main__":
    main()
