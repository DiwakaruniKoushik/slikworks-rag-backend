import logging
from typing import List

from app.config import settings
from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

# =============================================================================
# CONSTANTS
# =============================================================================

# Header/footer for the injected context block.
# HARA service looks for this exact header when parsing responses.
_CONTEXT_HEADER = "--- ISO 26262 REFERENCE CONTEXT ---"
_CONTEXT_FOOTER = "--- END ISO 26262 REFERENCE CONTEXT ---"

# Approximats chars-per-token ratio used for budget enforcement.
# Deliberately conservative (real Claude/GPT avg is ~4 chars/token).
_CHARS_PER_TOKEN = 4


# =============================================================================
# BUILDER
# =============================================================================

def build_context_block(chunks: List[RetrievedChunk]) -> str:
    """
    Format retrieved chunks into a structured context block for injection
    into Claude prompts.
 
    Enforces RAG_MAX_CONTEXT_TOKENS budget — truncates chunks (never splits
    mid-chunk) if the total would exceed the limit.
 
    Returns an empty string if chunks is empty, so callers can do:
        if context_block:
            prompt += context_block
 
    Format:
        --- ISO 26262 REFERENCE CONTEXT ---
        [1] Part 3, Clause 6.4.3 (requirement) | Score: 0.8821
        <chunk text>
 
        [2] Part 1, Clause 3.76 (definition) | Score: 0.8104
        <chunk text>
        --- END ISO 26262 REFERENCE CONTEXT ---
    """
    if not chunks:
        return ""
    
    max_chars = settings.RAG_MAX_CONTEXT_TOKENS * _CHARS_PER_TOKEN
    
    lines: List[str] = [_CONTEXT_HEADER]
    used_chars = len(_CONTEXT_HEADER) + len(_CONTEXT_FOOTER) + 4 # new lines
    
    included = 0
    dropped = 0
    
    for i, chunk in enumerate(chunks, start=1):
        header_line = (
            f"[{i}] Part {chunk.part}, Clause {chunk.clause} "
            f"({chunk.content_type}) | Score: {chunk.score:.4f}"
        )
        # +3 for the two new lines surrounding the chunk + blank separator
        chunk_text = chunk.text.strip()
        entry_chars = len(header_line) + len(chunk_text) + 3
        
        if used_chars + entry_chars > max_chars:
            logger.warning(
                f"[RAG:builder] Token budget reached after {included} chunks "
                f"— dropping {len(chunks) - included} remaining "
                f"(budget={settings.RAG_MAX_CONTEXT_TOKENS} tokens)"
            )
            dropped+=1
            continue
        
        lines.append(header_line)
        lines.append(chunk_text)
        lines.append("") # blank line between chunks
        
        used_chars == entry_chars
        included += 1
        
    lines.append(_CONTEXT_FOOTER)
    
    if dropped:
        logger.info(
            f"[RAG:builder] Included {included}/{len(chunks)} chunks, "
            f"dropped {dropped} due to token budget"
        )
    else:
        logger.info(f"[RAG:builder] Included all {included} chunks")
        
    return "\n".join(lines)