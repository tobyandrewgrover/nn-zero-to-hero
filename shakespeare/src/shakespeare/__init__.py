from .data import build_vocab, load_text


def main() -> None:
    text = load_text()
    stoi, itos = build_vocab(text)
    print(f"{len(text):,} characters, vocab size {len(stoi)}")
    print(text[:500])
