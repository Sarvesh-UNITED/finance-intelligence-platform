"""Standalone pipeline test script for the Finance Intelligence Platform.

Runs the full ingestion → transformation → embedding pipeline without
Prefect, useful for local development, debugging, and smoke-testing the
environment before deploying the orchestrated flow.

Usage:
    python test_pipeline.py
"""

import traceback

from ai.embeddings import run_embeddings
from pipeline.ingestion import run_ingestion
from pipeline.transformation import run_transformation
from utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Execute the full pipeline sequentially and report results at each step.

    Runs ingestion, transformation, and embedding in order. Prints the
    shape of the ingested DataFrames so the user can confirm data was
    retrieved before committing it to the database. On any failure the
    full traceback is printed to stdout and logged at ERROR level.

    Returns:
        None
    """
    try:
        # ------------------------------------------------------------------
        # Step 1 — Ingestion
        # ------------------------------------------------------------------
        logger.info("Step 1/3 — Starting data ingestion.")
        macro_df, etf_df = run_ingestion()

        print(f"\n{'='*60}")
        print("STEP 1 — INGESTION COMPLETE")
        print(f"  macro_df shape : {macro_df.shape}  "
              f"(rows={macro_df.shape[0]}, cols={macro_df.shape[1]})")
        print(f"  etf_df shape   : {etf_df.shape}  "
              f"(rows={etf_df.shape[0]}, cols={etf_df.shape[1]})")
        print(f"{'='*60}\n")
        logger.info(
            "Step 1/3 complete. macro_df=%s, etf_df=%s.",
            macro_df.shape,
            etf_df.shape,
        )

        # ------------------------------------------------------------------
        # Step 2 — Transformation & database load
        # ------------------------------------------------------------------
        logger.info("Step 2/3 — Starting transformation and database load.")
        run_transformation(macro_df, etf_df)

        print(f"{'='*60}")
        print("STEP 2 — TRANSFORMATION & LOAD COMPLETE")
        print("  Data cleaned and persisted to DuckDB.")
        print(f"{'='*60}\n")
        logger.info("Step 2/3 complete.")

        # ------------------------------------------------------------------
        # Step 3 — Embedding & vector store population
        # ------------------------------------------------------------------
        logger.info("Step 3/3 — Starting embedding pipeline.")
        run_embeddings(macro_df, etf_df)

        print(f"{'='*60}")
        print("STEP 3 — EMBEDDINGS COMPLETE")
        print("  Documents embedded and stored in ChromaDB.")
        print(f"{'='*60}\n")
        logger.info("Step 3/3 complete.")

        # ------------------------------------------------------------------
        # Summary
        # ------------------------------------------------------------------
        print(f"{'='*60}")
        print("ALL STEPS COMPLETED SUCCESSFULLY")
        print(f"  Macro rows ingested : {len(macro_df)}")
        print(f"  ETF rows ingested   : {len(etf_df)}")
        print(f"{'='*60}\n")
        logger.info("Full pipeline test completed successfully.")

    except Exception as exc:
        logger.error("Pipeline test failed: %s", exc, exc_info=True)
        print(f"\n{'='*60}")
        print("PIPELINE FAILED — full traceback below:")
        print(f"{'='*60}")
        traceback.print_exc()
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
