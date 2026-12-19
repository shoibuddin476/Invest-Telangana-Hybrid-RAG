"""Build the index from the PDF:  python ingest.py"""
import sys

from main import main

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "ingest"]
    sys.exit(main())