"""Post-uv-sync model bootstrap.

Handles the runtime artifacts that uv cannot lock:
  - NLTK corpora (punkt_tab, wordnet, wordnet_ic, averaged_perceptron_tagger_eng, brown)
  - wn Open English WordNet lexicon (oewn:2024) used by pywsd >=1.3
  - quantulum3 classifier retrain (`quantulum3-training -s`)

Run after `uv sync`:
    uv run python scripts/bootstrap_models.py

The spaCy `en_core_web_lg` model is NOT downloaded here — it's a URL dep
in pyproject.toml, so `uv sync` installs it directly.
"""
from __future__ import annotations

import argparse
import logging
import ssl
import subprocess
import sys
from typing import Callable

logger = logging.getLogger("dackar.bootstrap")

# Step name -> function. Ordered for predictable output; --only picks one.
STEPS: dict[str, Callable[[], None]] = {}


def _apply_insecure_ssl() -> None:
    """Disable SSL cert verification globally for downloads behind MITM proxies.

    Same trick as the old nltkDownloader.py. Off by default; opt in with
    --insecure-ssl.
    """
    try:
        _create_unverified = ssl._create_unverified_context  # type: ignore[attr-defined]
    except AttributeError:
        return
    ssl._create_default_https_context = _create_unverified


def install_nltk_corpora() -> None:
    """Download NLTK corpora used by dackar.similarity / dackar.text_processing."""
    import nltk

    corpora = [
        "punkt_tab",
        "wordnet",
        "wordnet_ic",
        "averaged_perceptron_tagger_eng",
        "brown",
    ]
    for name in corpora:
        logger.info("nltk.download(%s)", name)
        nltk.download(name, quiet=True)


STEPS["nltk"] = install_nltk_corpora


def install_wn_lexicon() -> None:
    """Download the Open English WordNet lexicon used by pywsd >=1.3.

    pywsd 1.3 disambiguates via the `wn` library instead of nltk WordNet, and
    lazily downloads `oewn:2024` on first use. Fetch it here so all network
    downloads happen in bootstrap, not mid-test. Idempotent: `wn.download`
    skips a lexicon that is already installed.
    """
    import wn

    lexicon = "oewn:2024"
    if any(lex.id == "oewn" and lex.version == "2024" for lex in wn.lexicons()):
        logger.info("wn lexicon %s already installed", lexicon)
        return
    logger.info("wn.download(%s)", lexicon)
    wn.download(lexicon)


STEPS["wn"] = install_wn_lexicon


def retrain_quantulum() -> None:
    """`quantulum3-training -s` — retrains classifier against installed sklearn."""
    logger.info("Retraining quantulum3 classifier")
    subprocess.check_call(["quantulum3-training", "-s"])


STEPS["quantulum"] = retrain_quantulum


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bootstrap runtime models/corpora for DACKAR.",
    )
    parser.add_argument(
        "--only",
        choices=sorted(STEPS),
        help="Run a single step instead of all (useful for partial CI envs).",
    )
    parser.add_argument(
        "--insecure-ssl",
        action="store_true",
        help="Disable SSL cert verification for downloads (MITM proxy workaround).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(format="%(message)s", level=logging.INFO)
    args = build_parser().parse_args(argv)

    if args.insecure_ssl:
        logger.warning("SSL verification disabled for this run")
        _apply_insecure_ssl()

    selected = [args.only] if args.only else list(STEPS)
    for name in selected:
        logger.info("=== %s ===", name)
        STEPS[name]()

    logger.info("Bootstrap complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
