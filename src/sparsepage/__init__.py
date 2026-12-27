"""SparsePage: decode attention that scores per-page key summaries and reads only the top pages (the rest are dropped)."""
from .cache import G, SparsePageCache, tokens_per_block
from .summaries import PAGE, RK, RK_FINAL, SIG, SIG_FINAL, final_scores, page_scores, summarize, top_dirs

__all__ = ["SparsePageCache", "page_scores", "final_scores", "summarize", "top_dirs", "tokens_per_block", "PAGE", "RK", "SIG", "RK_FINAL", "SIG_FINAL", "G"]
__version__ = "0.1.0"
