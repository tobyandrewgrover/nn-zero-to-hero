"""namegen: character-level name generation (makemore-style), plus model checkpointing."""

from namegen.data import load_words, build_vocab, split_words, build_dataset
from namegen.model import NameModel
from namegen.train import train, split_loss
from namegen.sampling import (
    NameScore,
    next_char_logprobs,
    score_name,
    sample_name,
    char_ngrams,
    similarity,
    generate_novel_names,
)
from namegen.checkpoint import (
    save_checkpoint, load_checkpoint, train_or_load, list_checkpoints, load_model,
)

__all__ = [
    "load_words", "build_vocab", "split_words", "build_dataset",
    "NameModel",
    "train", "split_loss",
    "NameScore", "next_char_logprobs", "score_name", "sample_name",
    "char_ngrams", "similarity", "generate_novel_names",
    "save_checkpoint", "load_checkpoint", "train_or_load", "list_checkpoints", "load_model",
]
