"""Canonical source identity (spec 3.4) and source extraction from DR Tulu tool outputs.

Verified formats (dr-tulu commit 9d7b0371, smoke run 2026-11-30):
  search tools : "<snippet id={call_id}-{index}>\n{Document.stringify()}\n</snippet>" blocks joined by "\n"
  S2 docs      : url=""; paper id lives only in raw_output["data"][j]["paper"]["corpusId"]
  browse       : ChainedTool(Jina -> Qwen3-8B reader); agent sees ONLY the reader's cleaned text (no id / url)
  citations    : <cite id="cid-i[,cid-j...]">statement</cite>
"""
import re
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .io_utils import sha1

TRACKING_PREFIXES = ("utm_", "fbclid", "gclid", "mc_", "ref", "spm", "igshid", "yclid", "_hs")


def canonical_url(url: Optional[str]) -> str:
    if not url:
        return ""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    try:
        s = urlsplit(url)
    except ValueError:
        return url.lower()
    host = (s.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if s.port and s.port not in (80, 443):
        host = f"{host}:{s.port}"
    q = [(k, v) for k, v in parse_qsl(s.query, keep_blank_values=True)
         if not k.lower().startswith(TRACKING_PREFIXES)]
    path = s.path.rstrip("/") or "/"
    return urlunsplit(("", host, path, urlencode(sorted(q)), ""))  # scheme-less, fragment dropped


def norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def text_hash(text: str) -> str:
    return sha1(norm_ws(text))


def s2_corpus_ids(raw_output: Optional[Dict[str, Any]]) -> List[Optional[str]]:
    """corpusIds aligned 1:1 with SemanticScholarSnippetSearchTool.extract_documents() output
    (replicates its filtering exactly)."""
    out: List[Optional[str]] = []
    for item in (raw_output or {}).get("data", []) or []:
        if not isinstance(item, dict):
            continue
        if "snippet" in item and "paper" in item:
            snip, paper = item.get("snippet", {}) or {}, item.get("paper", {}) or {}
            st = "" if snip.get("snippetKind") == "title" else (snip.get("text", "") or "").strip()
            title = (paper.get("title", "") or "").strip()
            if title or st:
                cid = paper.get("corpusId")
                out.append(str(cid) if cid is not None else None)
        elif "snippet" in item:
            if (item["snippet"].get("text", "") or "").strip():
                out.append(None)
    return out


def search_sources(tool_name: str, out: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Sources of a search step, from the serialized DocumentToolOutput dict."""
    docs = out.get("documents") or []
    if out.get("error"):
        return []
    cids = s2_corpus_ids(out.get("raw_output")) if tool_name == "snippet_search" else [None] * len(docs)
    if len(cids) != len(docs):
        cids = [None] * len(docs)
    srcs = []
    for i, doc in enumerate(docs):
        is_paper = tool_name == "snippet_search"
        text = doc.get("snippet") or ""
        url = doc.get("url") or ""
        pid = cids[i]
        if is_paper:
            source_id = f"s2:{pid}" if pid else (f"url:{canonical_url(url)}" if url else f"text:{text_hash(text)}")
        else:
            source_id = f"url:{canonical_url(url)}" if url else f"text:{text_hash(text)}"
        srcs.append(dict(
            source_id=source_id, text_hash=text_hash(text), type="paper" if is_paper else "web",
            url=url, canonical_url=canonical_url(url), paper_id=pid, title=doc.get("title") or "",
            text=text, rank=i, snippet_id=f"{out.get('call_id')}-{i}",
        ))
    return srcs


def browse_url_from_call(call_content: str) -> str:
    return (call_content or "").strip()


def browse_sources(url: str, out: Dict[str, Any]) -> List[Dict[str, Any]]:
    text = out.get("output") or ""
    return [dict(source_id=f"url:{canonical_url(url)}", text_hash=text_hash(text), type="page", url=url,
                 canonical_url=canonical_url(url), paper_id=None, title="", text=text, rank=0,
                 snippet_id=None)]


CITE_RE = re.compile(r'<cite\s+id=["\']?([^"\'>]+)["\']?\s*>(.*?)</cite>', re.DOTALL)


def parse_citations(answer: str) -> List[Dict[str, Any]]:
    cites = []
    for m in CITE_RE.finditer(answer or ""):
        ids = [x.strip() for x in m.group(1).split(",") if x.strip()]
        cites.append({"statement": m.group(2).strip(), "snippet_ids": ids})
    return cites


def cited_ids(answer: str) -> set:
    return {i for c in parse_citations(answer) for i in c["snippet_ids"]}
