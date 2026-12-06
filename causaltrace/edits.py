"""Deletion edit, blocking filter and sham (spec 3.3, 3.5).

Text-level surgery on DR Tulu's own formatting: a search step's output is
    "<tool_output>" + "\\n".join(f"<snippet id={call_id}-{i}>\\n{doc.stringify()}\\n</snippet>") + "</tool_output>"
Deleting source i drops its block (and one "\\n" separator); every other block stays byte-identical, ids are
NOT renumbered. If every block is removed, the tool's own empty-result message is emitted instead
("No results found for the query.", exactly what MCPSearchTool shows for zero documents).
Sham runs go through the identical code path with an empty target set (asserted to be the identity).
"""
from typing import Any, Dict, List, Optional, Tuple

NO_RESULTS_MSG = "No results found for the query."


def search_blocks(out) -> List[str]:
    return [f"<snippet id={out.call_id}-{i}>\n{doc.stringify()}\n</snippet>" for i, doc in enumerate(out.documents)]


def matches(src: Dict[str, Any], target: Dict[str, Any]) -> Optional[str]:
    if not target:
        return None
    if target.get("canonical_url") and src.get("canonical_url") == target["canonical_url"]:
        return "canonical_url"
    if target.get("paper_id") and src.get("paper_id") == target["paper_id"]:
        return "paper_id"
    if src.get("source_id") and src.get("source_id") == target.get("source_id"):
        return "source_id"
    if src.get("text") and src.get("text_hash") == target.get("text_hash"):
        return "text_hash"
    return None


def rebuild_search_text(tool_parser, out, keep_idx: List[int]) -> str:
    blocks = search_blocks(out)
    kept = [blocks[i] for i in keep_idx]
    inner = "\n".join(kept) if kept else NO_RESULTS_MSG
    return tool_parser.format_result(inner, out)


class Edit:
    """mode = 'delete' (target set) or 'sham' (target None, same code path)."""

    def __init__(self, mode: str, target: Optional[Dict[str, Any]], site_id: str):
        assert mode in ("delete", "sham")
        self.mode, self.target, self.site_id = mode, (target if mode == "delete" else None), site_id
        self.log: List[Dict[str, Any]] = []

    def describe(self):
        t = self.target or {}
        return {"mode": self.mode, "site_id": self.site_id,
                "target": {k: t.get(k) for k in ("source_id", "text_hash", "canonical_url", "paper_id", "type",
                                                 "snippet_id", "url")} if t else None}

    def blocks_url(self, url: str) -> bool:
        from .sources import canonical_url
        hit = bool(self.target and self.target.get("canonical_url") and canonical_url(url) == self.target["canonical_url"])
        if hit:
            self.log.append({"event": "browse_blocked", "url": url})
        return hit

    def filter_search_output(self, inner_tool, out, unedited: str, srcs: List[Dict[str, Any]]):
        """Later-step blocking. Returns (text, kept_sources, removed_sources)."""
        if getattr(out, "error", "") or not getattr(out, "documents", None):
            return unedited, srcs, []
        assert len(srcs) == len(out.documents)
        identity = rebuild_search_text(inner_tool.tool_parser, out, list(range(len(out.documents))))
        assert identity == unedited, "block reconstruction differs from DR Tulu formatting"
        keep, removed = [], []
        for i, s in enumerate(srcs):
            why = matches(s, self.target)
            (removed if why else keep).append(i)
            if why:
                self.log.append({"event": "search_result_blocked", "snippet_id": s["snippet_id"], "why": why})
        if not removed:
            return unedited, srcs, []
        text = rebuild_search_text(inner_tool.tool_parser, out, keep)
        return text, [srcs[i] for i in keep], [dict(srcs[i], blocked_by="later_step_blocking") for i in removed]


def edit_step_t_text(tool_parser, out, srcs: List[Dict[str, Any]], unedited: str, target_snippet_ids: List[str]):
    """Apply the step-t deletion (or sham with empty list) to a stored base step. Returns (text, removed)."""
    identity = rebuild_search_text(tool_parser, out, list(range(len(out.documents))))
    assert identity == unedited, "stored base step text != reconstructed text"
    keep = [i for i, s in enumerate(srcs) if s["snippet_id"] not in target_snippet_ids]
    if len(keep) == len(srcs):
        return unedited, []
    return rebuild_search_text(tool_parser, out, keep), [s for s in srcs if s["snippet_id"] in target_snippet_ids]
