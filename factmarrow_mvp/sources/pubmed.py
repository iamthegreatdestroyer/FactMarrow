"""PubMed access via the NCBI E-utilities (free, no API key for light use).

We use:
  * esearch  — find PMIDs for a query
  * esummary — JSON doc summaries (title, date, publication types)
  * efetch   — XML records, parsed for abstract, authors, journal, and the
               retraction linkage (CommentsCorrections RetractionIn/RetractionOf)

Retraction is the single most decision-relevant deterministic signal PubMed gives
us: a PublicationType of "Retracted Publication" means the article was formally
withdrawn from the record. That is a known, checkable fact — not an inference.

NCBI etiquette: generic ``tool`` identifier, no personal email (privacy), <=3 req/s
(enforced by the shared HTTP throttle). Light, read-only use only.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .http_cache import HttpCache

_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_TOOL = "FactMarrow-MVP"

RETRACTED_PUBLICATION = "Retracted Publication"
RETRACTION_OF = "Retraction of Publication"


@dataclass
class PubMedRecord:
    pmid: str
    title: str = ""
    abstract: str = ""
    journal: str = ""
    year: str = ""
    authors: List[str] = field(default_factory=list)
    publication_types: List[str] = field(default_factory=list)
    retraction_in: List[str] = field(default_factory=list)   # notices retracting this
    retraction_of: List[str] = field(default_factory=list)

    @property
    def is_retracted(self) -> bool:
        return (RETRACTED_PUBLICATION in self.publication_types) or bool(self.retraction_in)

    @property
    def is_retraction_notice(self) -> bool:
        return (RETRACTION_OF in self.publication_types) or bool(self.retraction_of)

    @property
    def url(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


def esearch(cache: HttpCache, term: str, retmax: int = 20) -> Dict:
    raw = cache.get(f"{_BASE}/esearch.fcgi", {
        "db": "pubmed", "term": term, "retmode": "json",
        "retmax": retmax, "sort": "relevance", "tool": _TOOL,
    })
    data = json.loads(raw)
    res = data.get("esearchresult", {})
    return {"count": int(res.get("count", 0)), "pmids": res.get("idlist", [])}


def _text(el: Optional[ET.Element]) -> str:
    if el is None:
        return ""
    return "".join(el.itertext()).strip()


def efetch(cache: HttpCache, pmid: str) -> PubMedRecord:
    raw = cache.get(f"{_BASE}/efetch.fcgi", {
        "db": "pubmed", "id": pmid, "retmode": "xml", "tool": _TOOL,
    }, accept="application/xml")
    rec = PubMedRecord(pmid=str(pmid))
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return rec
    art = root.find(".//PubmedArticle")
    if art is None:
        return rec

    rec.title = _text(art.find(".//Article/ArticleTitle"))
    abstracts = [_text(a) for a in art.findall(".//Abstract/AbstractText")]
    rec.abstract = "\n".join(x for x in abstracts if x)
    rec.journal = _text(art.find(".//Journal/Title"))

    year = art.find(".//JournalIssue/PubDate/Year")
    if year is not None:
        rec.year = _text(year)
    else:
        rec.year = _text(art.find(".//JournalIssue/PubDate/MedlineDate"))[:4]

    for au in art.findall(".//AuthorList/Author"):
        last = _text(au.find("LastName"))
        fore = _text(au.find("ForeName")) or _text(au.find("Initials"))
        name = (f"{fore} {last}").strip()
        if name:
            rec.authors.append(name)

    rec.publication_types = [
        _text(pt) for pt in art.findall(".//PublicationTypeList/PublicationType")
    ]

    for cc in art.findall(".//CommentsCorrectionsList/CommentsCorrections"):
        ref = cc.get("RefType", "")
        linked = _text(cc.find("PMID"))
        if ref == "RetractionIn":
            rec.retraction_in.append(linked or _text(cc.find("RefSource")))
        elif ref == "RetractionOf":
            rec.retraction_of.append(linked or _text(cc.find("RefSource")))
    return rec


def summarize_records(cache: HttpCache, pmids: List[str], limit: int = 10) -> List[PubMedRecord]:
    out: List[PubMedRecord] = []
    for pmid in pmids[:limit]:
        out.append(efetch(cache, pmid))
    return out
