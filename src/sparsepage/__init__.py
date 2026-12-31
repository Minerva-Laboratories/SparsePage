"""SparsePage: decode attention that scores per-page key summaries and reads only the top pages (the rest are dropped).
The defaults are the final read; OLD_READ holds the options of the first public version."""
from .cache import CLUSTER_WIN, EXACT_READ, G, KEEP, OLD_READ, SHARED_V1, ClusteredPageCache, SparsePageCache, tokens_per_block
from .clustered import query_metric
from .host import PageStage
from .summaries import (PAGE, RK, RK_FINAL, RK_OLD, SIG, SIG_FINAL, SIG_OLD, final_scores, group_scores, page_scores,
                        summarize, top_dirs)

__all__ = ["SparsePageCache", "PageStage", "ClusteredPageCache", "OLD_READ", "SHARED_V1", "query_metric", "page_scores", "group_scores",
           "final_scores", "summarize", "top_dirs", "tokens_per_block", "PAGE", "RK", "SIG", "RK_FINAL", "SIG_FINAL",
           "RK_OLD", "SIG_OLD", "KEEP", "EXACT_READ", "CLUSTER_WIN", "G"]
__version__ = "0.3.0rc1"
