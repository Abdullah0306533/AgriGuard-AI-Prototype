"""Batch ingestion script for loading raw wheat PDFs into ChromaDB."""

from pathlib import Path

import app.config  # noqa: F401

from services.data_extractor import HybridPDFReader
from utils.document_tracker import update_record, check_record, mark_processed
from database.chroma import store_processed_data

# Project paths are kept relative to the repository root for repeatable runs.
BASE_DIR = Path(__file__).parent.parent
DATA_DIR_RAW = BASE_DIR / "data" / "raw" / "wheat"
BASE_DIR_PROCESSED = BASE_DIR / "data" / "processed"
PROCESSED_FILES_JSON = BASE_DIR_PROCESSED / "processed_files.json"

files = DATA_DIR_RAW.glob("*.pdf")
update_record(DATA_DIR_RAW, PROCESSED_FILES_JSON)

for file in files:
    FILE_PATH = DATA_DIR_RAW / file.name

    print(f"\nChecking: {file.name}")

    try:
        # Skip files that have already been embedded with the current size.
        if not check_record(PROCESSED_FILES_JSON, FILE_PATH):
            print(f"Skipped: {file.name} is already processed.")
            continue

        print(f"Processing: {file.name}")

        # Convert PDF pages into LlamaIndex documents.
        data = HybridPDFReader().load_data(path=FILE_PATH)
        print(f"Loaded {file.name}")

        # Persist embeddings in the shared wheat disease collection.
        store_processed_data(
            path=BASE_DIR_PROCESSED,
            documents=data,
            collection_name="wheat_diseases",  # Better than file.name
        )
        print(f"Stored '{file.name}' in ChromaDB.")

        # Mark the file as processed only after Chroma storage succeeds.
        mark_processed(FILE_PATH, PROCESSED_FILES_JSON)
        print(f"Processed '{file.name}' in ChromaDB.")

        print(f"Updated record for {file.name}")

    except FileNotFoundError:
        print(f"ERROR:   File not found: {FILE_PATH}")

    except PermissionError:
        print(f"ERROR: Permission denied: {FILE_PATH}")

    except Exception as e:
        print(f"ERROR while processing '{file.name}': {e}")

print("\nAll files checked.")

