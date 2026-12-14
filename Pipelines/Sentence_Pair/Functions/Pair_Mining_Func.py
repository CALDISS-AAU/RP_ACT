from sentence_transformers import SentenceTransformer
from datasets import load_dataset



from Shared_Functions.modelling_functions import load_dataset, build_sentence_transformer


# Load a Sentence Transformer model
def _load_model(
    path: str
): 
    model = SentenceTransformer(path, local_files_only=True)

    return model


def _load_dataset(
    corpus_path: str,
    query_path: str
):

# Load a dataset to mine hard negatives from
dataset = load_dataset("sentence-transformers/natural-questions", split="train")
dataset
Dataset({
    features: ['query', 'answer'],
    num_rows: 100231
})
dataset = mine_hard_negatives(
    dataset=dataset,
    model=model,
    range_min=10,
    range_max=50,
    max_score=0.8,
    relative_margin=0.05,
    num_negatives=5,
    sampling_strategy="random",
    output_scores=True,
    output_format=
    batch_size=128,
    use_faiss=True,
)