import logging
from typing import List

from app.config import settings
from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

# =============================================================================
# CONSTANTS
# =============================================================================

_ISO26262_HEADER = "--- ISO 26262 REFERENCE CONTEXT ---"
_ISO26262_FOOTER = "--- END ISO 26262 REFERENCE CONTEXT ---"

_ISO21448_HEADER = "--- ISO 21448 (SOTIF) REFERENCE CONTEXT ---"
_ISO21448_FOOTER = "--- END ISO 21448 (SOTIF) REFERENCE CONTEXT ---"

_CHARS_PER_TOKEN = 4


# =============================================================================
# BUILDER
# =============================================================================

def build_context_block(chunks: List[RetrievedChunk]) -> str:
    """
    Format retrieved chunks into a structured context block for injection
    into Claude prompts.

    Supports both ISO 26262 and ISO 21448 chunks — uses appropriate
    header/footer based on the standard of the first chunk.

    Enforces RAG_MAX_CONTEXT_TOKENS budget — truncates at chunk boundaries
    (never mid-chunk) if the total would exceed the limit.

    Returns an empty string if chunks is empty so callers can guard with:
        if context_block:
            prompt += context_block

    Format (ISO 26262):
        --- ISO 26262 REFERENCE CONTEXT ---
        [1] Part 3, Clause 6.4.3 (requirement) | Score: 0.8821
        <chunk text>

        [2] Part 1, Clause 3.76 (definition) | Score: 0.8104
        <chunk text>
        --- END ISO 26262 REFERENCE CONTEXT ---

    Format (ISO 21448):
        --- ISO 21448 (SOTIF) REFERENCE CONTEXT ---
        [1] Clause 6.3 (requirement) | Score: 0.8712
        <chunk text>

        [2] Clause 4.2.1 (guidance) | Score: 0.8104
        <chunk text>
        --- END ISO 21448 (SOTIF) REFERENCE CONTEXT ---
    """
    if not chunks:
        return ""

    # Determine header/footer from the standard of the first chunk
    standard = chunks[0].standard if chunks else "iso26262"
    if standard == "iso21448":
        header, footer = _ISO21448_HEADER, _ISO21448_FOOTER
    else:
        header, footer = _ISO26262_HEADER, _ISO26262_FOOTER

    max_chars  = settings.RAG_MAX_CONTEXT_TOKENS * _CHARS_PER_TOKEN
    lines: List[str] = [header]
    used_chars = len(header) + len(footer) + 4  # 4 for surrounding newlines

    included = 0
    dropped  = 0

    for i, chunk in enumerate(chunks, start=1):
        # Build the chunk header line based on standard
        if chunk.standard == "iso21448":
            header_line = (
                f"[{i}] Clause {chunk.clause} "
                f"({chunk.content_type}) | Score: {chunk.score:.4f}"
            )
        else:
            part_label = f"Part {chunk.part}, " if chunk.part is not None else ""
            header_line = (
                f"[{i}] {part_label}Clause {chunk.clause} "
                f"({chunk.content_type}) | Score: {chunk.score:.4f}"
            )

        chunk_text  = chunk.text.strip()
        entry_chars = len(header_line) + len(chunk_text) + 3  # header + text + blank line

        if used_chars + entry_chars > max_chars:
            logger.warning(
                f"[RAG:builder] Token budget reached after {included} chunks "
                f"— dropping {len(chunks) - included} remaining "
                f"(budget={settings.RAG_MAX_CONTEXT_TOKENS} tokens)"
            )
            dropped += 1
            continue

        lines.append(header_line)
        lines.append(chunk_text)
        lines.append("")  # blank line between chunks

        used_chars += entry_chars  # fixed: was "used_chars == entry_chars" (comparison no-op)
        included   += 1

    lines.append(footer)

    if dropped:
        logger.info(
            f"[RAG:builder] Included {included}/{len(chunks)} chunks, "
            f"dropped {dropped} due to token budget"
        )
    else:
        logger.info(f"[RAG:builder] Included all {included} chunks")

    return "\n".join(lines)