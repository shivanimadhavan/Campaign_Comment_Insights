
"""Fetch aggregate adverse-event reaction counts from openFDA into SQLite.

Run from project root: python -m src.fda_client
openFDA requires no key; Gemini filtering uses the project .env.

These are reported adverse-event counts, not reaction rates
or proof that a drug caused a reaction.
"""

import argparse
import json
import os
from pathlib import Path
import re
import time
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sqlalchemy import delete, select

from src.database import FDAReaction, Product, SessionLocal, init_db


API_URL = "https://api.fda.gov/drug/event.json"
REACTION_FIELD = "patient.reaction.reactionmeddrapt.exact"
TOP_REACTIONS = 10
CANDIDATE_COUNT = 50

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

SEARCH_FIELDS = [
    "patient.drug.openfda.substance_name",
    "patient.drug.openfda.generic_name",
]


def normalize_ingredient(raw: str) -> str:
    """Remove dosage strength and expand common ingredient abbreviations."""

    value = (raw or "").strip()

    # Remove strengths such as 50 mg, 680 mg, 1%, and 0.5%.
    value = re.sub(
        r"\s+\d+(?:[.,]\d+)?\s*(?:(?:mg|mcg|µg|g)\b|%).*$",
        "",
        value,
        flags=re.I,
    )

    # Expand HCl to hydrochloride.
    value = re.sub(
        r"\bHCl\b",
        "hydrochloride",
        value,
        flags=re.I,
    )

    return " ".join(value.split())


def filter_clinical_reactions(reactions: list[dict], limit: int) -> list[dict]:
    """Use Gemini to select clinical terms, preserving FDA terms and counts."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing from .env")

    terms = [item["reaction"] for item in reactions]
    prompt = (
        "Select terms describing clinical signs, symptoms, or adverse medical "
        "conditions from the following openFDA reported terms. Exclude "
        "non-clinical events such as medication use issues, lack of efficacy, "
        "administrative events and product quality issues. Do not infer causality. "
        "Return only a JSON array of exact terms copied from the input. "
        "Do not invent, rename, or translate terms. Return all qualifying terms.\n"
        + json.dumps(terms, ensure_ascii=False)
    )

    try:
        with genai.Client(api_key=api_key) as client:
            response = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=list[str],
                    temperature=0,
                ),
            )
        selected = json.loads(response.text or "null")
    except Exception as exc:
        raise RuntimeError("Gemini reaction filtering failed") from exc

    if not isinstance(selected, list) or any(
        not isinstance(term, str) or term not in terms for term in selected
    ):
        raise ValueError("Gemini returned invalid reaction terms")

    selected_terms = set(selected)
    filtered = [item for item in reactions if item["reaction"] in selected_terms]
    if not filtered:
        raise ValueError("Gemini selected no clinical reactions; preserving stored data")

    if len(filtered) < limit:
        print(f"Only {len(filtered)} clinical reactions found (requested {limit})")

    return filtered[:limit]


def get_top_reactions(
    ingredient: str,
    limit: int = TOP_REACTIONS,
) -> list[dict]:
    """Retrieve aggregated reactions using openFDA count queries."""

    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")

    safe_ingredient = ingredient.replace('"', "").replace("\\", "")

    if not safe_ingredient.strip():
        raise ValueError("Ingredient cannot be empty")

    # Try substance_name first, then generic_name if no records match.
    for search_field in SEARCH_FIELDS:

        params = {
            "search": f'{search_field}:"{safe_ingredient}"',
            "count": REACTION_FIELD,
            "limit": min(max(CANDIDATE_COUNT, limit * 5), 1000),
        }

        for attempt in range(3):
            try:
                response = requests.get(
                    API_URL,
                    params=params,
                    timeout=25,
                )

                # A 404 means this query has no matching reports.
                if response.status_code == 404:
                    print(
                        f"No results using {search_field} "
                        f"for {ingredient}"
                    )
                    break

                # Retry temporary errors.
                if response.status_code in (
                    429, 500, 502, 503, 504
                ):
                    if attempt < 2:
                        time.sleep(2 ** attempt)
                        continue

                response.raise_for_status()

                data = response.json()
                results = data.get("results")

                if not isinstance(results, list):
                    raise ValueError(
                        "openFDA response missing results list"
                    )

                cleaned = []

                for item in results:
                    term = item.get("term")
                    count = item.get("count")

                    if (
                        isinstance(term, str)
                        and term.strip()
                        and type(count) is int
                        and count >= 0
                    ):
                        cleaned.append({
                            "reaction": term.strip(),
                            "report_count": count,
                        })

                if cleaned:
                    print(f"Matched using {search_field}")
                    return filter_clinical_reactions(cleaned, limit)

                # A successful response without usable counts is
                # treated as an error, not silently as no matches.
                raise ValueError(
                    f"No usable reaction counts for {ingredient}"
                )

            except (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
            ):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    raise LookupError(
        f"No openFDA reports matched ingredient {ingredient!r} "
        "using substance_name or generic_name"
    )


def refresh_fda_reactions(limit: int = TOP_REACTIONS) -> dict:
    """Update each product atomically and preserve data on failures."""

    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")

    init_db()

    with SessionLocal() as session:
        products = session.execute(
            select(
                Product.product_id,
                Product.product_name,
                Product.active_ingredient,
            )
        ).all()

    stats = {
        "updated_products": 0,
        "failed_products": 0,
        "reactions_saved": 0,
    }

    if not products:
        print(
            "No products found. First run: "
            "python main.py data/delivery_1"
        )
        return stats

    for product_id, name, raw_ingredient in products:

        ingredient = normalize_ingredient(raw_ingredient)

        if not ingredient:
            stats["failed_products"] += 1
            print(f"SKIP {name}: no active ingredient")
            continue

        try:
            reactions = get_top_reactions(ingredient, limit)

            # Replace stored reactions only after a successful request.
            with SessionLocal.begin() as session:

                session.execute(
                    delete(FDAReaction).where(
                        FDAReaction.product_id == product_id
                    )
                )

                session.add_all([
                    FDAReaction(
                        product_id=product_id,
                        reaction=r["reaction"],
                        report_count=r["report_count"],
                    )
                    for r in reactions
                ])

            stats["updated_products"] += 1
            stats["reactions_saved"] += len(reactions)

            print(
                f"SAVED {name} ({ingredient}): "
                f"{len(reactions)} reaction counts"
            )

        except (
            requests.RequestException,
            LookupError,
            ValueError,
            RuntimeError,
        ) as exc:

            stats["failed_products"] += 1

            print(
                f"FAILED {name} ({ingredient}): "
                f"{type(exc).__name__}: {exc}"
            )

    print(
        f"Updated at "
        f"{datetime.now(timezone.utc).isoformat()} (UTC)"
    )

    return stats


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Refresh openFDA reported reactions for each product"
        )
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=TOP_REACTIONS,
        help="Top reactions per ingredient (default 10)",
    )

    args = parser.parse_args()

    print(refresh_fda_reactions(limit=args.limit))
