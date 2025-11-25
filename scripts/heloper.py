def load_amharic_corpus(file_path: str) -> str:
    """Load Amharic corpus from .txt file."""
    print(f"Loading corpus from: {file_path}")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        print(f"Corpus loaded successfully. Size: {len(text)} characters")
        return text
    except Exception as e:
        print(f"Error loading file: {e}")
        return ""