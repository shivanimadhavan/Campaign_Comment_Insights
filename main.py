"""
Main entry point for the Campaign Comment Insights pipeline.

Processes incoming CSV deliveries by validating, cleaning, and loading
records into the database, enriching product data with openFDA reactions,
and exporting existing comment classifications.

LLM classification and evaluation are handled separately to support
asynchronous batch processing and independent performance evaluation.
"""

import argparse
import sys
from pathlib import Path

from src.pipeline import process_delivery

PROJECT_ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Ingest and clean one delivery, refresh openFDA, and export saved classifications."
    )
    parser.add_argument("delivery_folder", type=Path,
                        help="Delivery folder, e.g. data/delivery_2")
    parser.add_argument("--ingest-only", action="store_true",
                        help="Only clean and load CSV records into SQLite")
    parser.add_argument("--skip-fda", action="store_true",
                        help="Skip the openFDA refresh")
    args = parser.parse_args(argv)

    folder = args.delivery_folder.expanduser()
    if not folder.is_absolute() and not folder.is_dir():
        folder = PROJECT_ROOT / folder
    if not folder.is_dir():
        parser.error(f"Delivery folder does not exist: {folder}")

    try:
        print(f"\n[1/3] Ingesting and cleaning {folder.name} ...", flush=True)
        process_delivery(folder)

        if args.ingest_only:
            print("\nIngestion complete. FDA refresh and export were skipped.")
            print("LLM classification is a separate Batch API step.")
            return 0

        if args.skip_fda:
            print("\n[2/3] openFDA refresh skipped (--skip-fda).")
        else:
            from src.fda_client import refresh_fda_reactions
            print("\n[2/3] Refreshing openFDA reactions ...", flush=True)
            fda = refresh_fda_reactions()
            print(f"openFDA summary: {fda}")
            if fda.get("failed_products"):
                print("WARNING: Some openFDA products could not be refreshed.",
                      file=sys.stderr)

        from src.export import export_classifications
        print("\n[3/3] Exporting current saved classifications ...", flush=True)
        exported = export_classifications()
        print(f"\nCSV export: {exported['path']}")
        if exported.get("pending_classification"):
            print(f"NOTE: {exported['pending_classification']} nonblank comments still need classification.")
            print("Use batch_api.py prepare / submit / status / collect to fill them.")
        if exported.get("blank_text"):
            print(f"NOTE: {exported['blank_text']} blank-text comments were excluded from classification.")
        print("\nDelivery processing finished. Bonus A evaluation is separate.")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"\nPipeline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
