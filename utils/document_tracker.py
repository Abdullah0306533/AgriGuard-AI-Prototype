"""Track raw PDF processing state for incremental ingestion runs."""

import json
from pathlib import Path

def load_record(json_path):
    """Load the processed-file registry or return an empty registry."""
    if Path(json_path).exists():
        with open(json_path, "r") as f:
            record = json.load(f)
    else:
        record = {}
    return record


def save_record(record, json_path):
    """Persist the processed-file registry to disk."""

    with open(json_path, "w") as f:
        json.dump(record, f, indent=2)


def update_record(folder_path, json_path,):
    """Refresh the registry with new or changed PDF files."""
    record = load_record(json_path)

    for file in folder_path.glob("*.pdf"):
        current_size = file.stat().st_size

        if file.name not in record:
            # Case one: brand-new file
            record[file.name] = {
                "file_size": current_size,
                "state": "unprocessed"
            }
        elif record[file.name]["file_size"] != current_size:
            # Case two: file changed
            record[file.name]["file_size"] = current_size
            record[file.name]["state"] = "unprocessed"
        # Case three: unchanged, do nothing

    save_record(record, json_path)
    return record
from pathlib import Path

def check_record(json_path, file_path):
    """Return True when a PDF should be processed or reprocessed."""
    record = load_record(json_path)

    file_name = Path(file_path).name

    # File not in record
    if file_name not in record:
        return True

    # File exists but is unprocessed
    if record[file_name]["state"] == "unprocessed":
        return True

    return False
def mark_processed(file_path, json_path):
    """Mark a PDF as processed after successful ingestion."""
    record = load_record(json_path)
    file_name = Path(file_path).name
    record[file_name]["state"] = "processed"
    save_record(record, json_path)
