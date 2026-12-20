"""Configuration for dataset ingestion."""

MAX_FILE_SIZE_MB = 2000
MAX_ROWS = 2000000
MAX_COLUMNS = 300
SUPPORTED_EXTENSIONS = {".csv"}
MISSING_MARKERS = [
    "",
    "NA",
    "N/A",
    "n/a",
    "NaN",
    "nan",
    "NULL",
    "null",
    "#N/A",
]
