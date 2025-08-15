import io
import json
import re
from dataclasses import dataclass, asdict
from datetime import datetime
from statistics import median
from typing import List, Dict, Any, Optional

import streamlit as st

# Configurable Rules

HEADING_MIN_LEN = 2            # ignore 1-char lines (often bullets)
HEADING_MAX_WORDS = 16         # short lines are more likely headings
HEADING_DISALLOW_TRAIL_PUNCT = True  # headings rarely end with '.' or ':'

# Numbered heading regexes (order matters: match more specific first)
NUMBER_PATTERNS = [
    r"^\d+\.\d+\.\d+\s+",          # 1.2.3  ...
    r"^\d+\.\d+\s+",               # 1.2 ...
    r"^\d+\)\s+",                  # 1) ...
    r"^\(\d+\)\s+",                # (1) ...
    r"^[A-Z]\.\s+",                # A. ...
    r"^[A-Z]\)\s+",                # A) ...
    r"^\([A-Z]\)\s+",              # (A) ...
    r"^[IVXLCDM]+\.\s+",           # I. II. III. ...
]

# Keywords that are often top-level headings in insurance docs
HEADING_KEYWORDS = [
    "coverage", "exclusions", "definitions", "benefits", "limitations",
    "conditions", "eligibility", "claims", "appeals", "general provisions",
    "termination", "schedule", "endorsements", "riders", "policy",
]

# Normalization Helpers

def normalize_ligatures(text: str) -> str:
    lig_map = {
        "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl",
        "–": "-", "—": "-", "": "\n"
    }
    for k, v in lig_map.items():
        text = text.replace(k, v)
    return text

def unhyphenate_linebreaks(text: str) -> str:
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)

def collapse_weird_spaces(text: str) -> str:
    text = text.replace("\u00A0", " ")
    return re.sub(r"[ \t]{2,}", " ", text)

def normalize_text(text: str) -> str:
    text = normalize_ligatures(text)
    text = unhyphenate_linebreaks(text)
    text = collapse_weird_spaces(text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text

# Extraction (PyMuPDF → dict)

def pymupdf_extract_dict(file_bytes: bytes) -> Dict[str, Any]:
    import fitz  # PyMuPDF
    pages = []
    meta = {}
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        try:
            md = doc.metadata or {}
            meta = {k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                    for k, v in md.items() if v is not None}
        except Exception:
            meta = {}
        for pno, page in enumerate(doc, start=1):
            # dict mode preserves blocks/lines/spans with font/size/flags
            info = page.get_text("dict")
            pages.append({"page": pno, "dict": info})
    return {"engine": "pymupdf", "pages": pages, "metadata": meta}

# Heading Detection

@dataclass
class Line:
    page: int
    text: str
    size: float
    bold: bool
    is_caps: bool
    y0: float  # top coordinate (for order within page)

def collect_lines_with_layout(doc_dict: Dict[str, Any]) -> List[Line]:
    lines: List[Line] = []
    for p in doc_dict["pages"]:
        pno = p["page"]
        for block in p["dict"].get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                # aggregate spans into one line: choose max size, any bold, and concat text
                texts = []
                sizes = []
                bolds = []
                for span in line.get("spans", []):
                    t = span.get("text", "")
                    if t:
                        texts.append(t)
                        sizes.append(float(span.get("size", 0)))
                        flags = int(span.get("flags", 0))
                        bolds.append(bool(flags & 2))  # PyMuPDF flag 2 ≈ bold
                if not texts:
                    continue
                txt = "".join(texts).strip()
                if not txt:
                    continue
                size = max(sizes) if sizes else 0.0
                bold = any(bolds)
                is_caps = (txt.upper() == txt) and (re.search(r"[A-Za-z]", txt) is not None)
                y0 = float(line.get("bbox", [0, 0, 0, 0])[1])
                lines.append(Line(page=pno, text=txt, size=size, bold=bold, is_caps=is_caps, y0=y0))
    # Keep document order: page asc, then y0 asc
    lines.sort(key=lambda L: (L.page, L.y0))
    return lines

def guess_font_thresholds(lines: List[Line]) -> Dict[str, float]:
    # Use percentiles to decide what's "big" vs "body"
    sizes = sorted([l.size for l in lines if l.size > 0])
    if not sizes:
        return {"body": 10.0, "h3": 11.0, "h2": 12.0, "h1": 14.0}
    med = median(sizes)
    # simple tiers based on median
    return {
        "body": med,
        "h3": med + 0.5,
        "h2": med + 1.5,
        "h1": med + 3.0,
    }

def looks_like_heading(text: str) -> bool:
    if len(text) < HEADING_MIN_LEN:
        return False
    if HEADING_DISALLOW_TRAIL_PUNCT and text.strip()[-1:] in [".", ":", ";", ","]:
        return False
    words = text.strip().split()
    if len(words) > HEADING_MAX_WORDS:
        return False
    # numbered patterns or keyword hits boost likelihood
    if any(re.search(p, text) for p in NUMBER_PATTERNS):
        return True
    lw = text.lower()
    if any(k in lw for k in HEADING_KEYWORDS):
        return True
    # fallback: all caps short lines often headings
    return False

def heading_level(line: Line, thresholds: Dict[str, float]) -> int:
    """Return 1,2,3 for heading levels, 0 for body."""
    score = 0
    if line.size >= thresholds["h1"]:
        score += 3
    elif line.size >= thresholds["h2"]:
        score += 2
    elif line.size >= thresholds["h3"]:
        score += 1
    if line.bold:
        score += 1
    if line.is_caps and len(line.text.split()) <= 10:
        score += 1
    if looks_like_heading(line.text):
        score += 1

    # Map score to level heuristically
    if score >= 5:
        return 1
    if score >= 3:
        return 2
    if score >= 2:
        return 3
    return 0

# Build Hierarchy

@dataclass
class SectionNode:
    title: str
    level: int
    page_start: int
    page_end: int
    content: List[str]

    def to_dict(self):
        return {
            "title": self.title,
            "level": self.level,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "content": "\n".join(self.content).strip(),
        }

def build_sections(lines: List[Line], thresholds: Dict[str, float]) -> List[SectionNode]:
    nodes: List[SectionNode] = []
    stack: List[SectionNode] = []

    def push_node(node: SectionNode):
        nonlocal stack, nodes
        # finalize page_end of previous top when pushing a new top-level
        if node.level == 1 and stack:
            stack[0].page_end = max(stack[0].page_end, node.page_start)
        stack = [s for s in stack if s.level < node.level]  # pop deeper/equal levels
        stack.append(node)
        nodes.append(node)

    # Iterate lines; whenever we detect a heading, start a new node
    for ln in lines:
        lvl = heading_level(ln, thresholds)
        if lvl > 0:
            # close page_end for any sections currently open on previous page
            for s in stack:
                s.page_end = max(s.page_end, ln.page)
            push_node(SectionNode(title=ln.text, level=lvl, page_start=ln.page, page_end=ln.page, content=[]))
        else:
            # body text goes to the deepest open section, else to a synthetic root
            target = stack[-1] if stack else None
            if target is None:
                # create a synthetic "Document" root if nothing yet
                root = SectionNode("Document", 1, ln.page, ln.page, [])
                push_node(root)
                target = root
            target.content.append(ln.text)
            target.page_end = max(target.page_end, ln.page)

    return nodes

def sections_to_tree(nodes: List[SectionNode]) -> List[Dict[str, Any]]:
    # Convert flat list with level to nested JSON (children[])
    root: Dict[int, Dict[str, Any]] = {0: {"children": []}}  # virtual root
    stack: List[Dict[str, Any]] = [root[0]]
    current_levels: List[int] = [0]

    def new_item(n: SectionNode) -> Dict[str, Any]:
        return {
            "title": n.title,
            "level": n.level,
            "page_start": n.page_start,
            "page_end": n.page_end,
            "content": n.content and "\n".join(n.content).strip() or "",
            "children": [],
        }

    for n in nodes:
        # pop to parent level
        while current_levels and current_levels[-1] >= n.level:
            stack.pop()
            current_levels.pop()
        parent = stack[-1]
        item = new_item(n)
        parent["children"].append(item)
        stack.append(item)
        current_levels.append(n.level)

    return root[0]["children"]

# UI

st.set_page_config(page_title="PDF → Structured JSON (No AI)", layout="wide")
st.title("PDF → Structured JSON (Rule-Based, No AI APIs)")

st.write(
    "Upload a PDF. Choose **Raw Pages** to see page text, or **Structured Sections** "
    "to view rule-based sectioning (headings via font size/bold/caps/numbering). "
    "You can copy from screen or download JSON/TXT."
)

uploaded = st.file_uploader("Choose a PDF", type=["pdf"])

col_mode, col_opts = st.columns([1, 2])
with col_mode:
    view_mode = st.radio(
        "View mode",
        ["Structured Sections (recommended)", "Raw Pages"],
        index=0
    )
with col_opts:
    text_mode = st.radio(
        "Text normalization",
        ["Verbatim (exact extractor output)", "Normalized (mild, safe fixes)"],
        index=0
    )
    show_page_numbers = st.checkbox("Include page markers in .txt", value=True)

if uploaded:
    file_bytes = uploaded.read()
    with st.spinner("Extracting with layout…"):
        try:
            doc = pymupdf_extract_dict(file_bytes)
        except Exception as e:
            st.error(f"Extraction failed: {e}")
            st.stop()

    engine = doc.get("engine", "pymupdf")
    pages = doc["pages"]
    st.success(f"Extracted with **{engine}** • {len(pages)} page(s).")

    # Collect lines with layout and (optionally) normalize body text for display
    lines = collect_lines_with_layout(doc)
    thresholds = guess_font_thresholds(lines)

    # Prepare two outputs:
    # 1) Raw pages text
    raw_pages = []
    for p in pages:
        # fallback text if someone prefers classic page.get_text("text")
        # We rebuild page text from lines for consistency with normalization choice
        page_lines = [l.text for l in lines if l.page == p["page"]]
        page_text = "\n".join(page_lines)
        if text_mode.startswith("Normalized"):
            page_text = normalize_text(page_text)
        raw_pages.append({"page": p["page"], "text": page_text})

    # 2) Structured sections
    structured_lines = []
    for l in lines:
        t = normalize_text(l.text) if text_mode.startswith("Normalized") else l.text
        structured_lines.append(Line(page=l.page, text=t, size=l.size, bold=l.bold, is_caps=l.is_caps, y0=l.y0))

    nodes = build_sections(structured_lines, thresholds)
    tree = sections_to_tree(nodes)

    # JSON payload
    payload = {
        "document": {
            "source_file": uploaded.name,
            "extracted_at": datetime.utcnow().isoformat() + "Z",
            "engine": engine,
        },
        "structured_sections": tree,   # nested sections
        "pages": raw_pages,            # plain page text
        "metadata": doc.get("metadata", {}),
        "notes": {
            "sectioning": "Rule-based: font size tiers, bold/all-caps signals, numbering patterns, short-line length.",
            "ai_used": False
        }
    }

    # Display
    if view_mode.startswith("Structured"):
        st.subheader("Structured Sections (rule-based)")
        # Compact viewer
        def render_items(items, depth=0):
            for it in items:
                title = it["title"] or "(untitled)"
                label = f"{'  ' * depth}• {title}  [p.{it['page_start']}-{it['page_end']}]"
                with st.expander(label, expanded=(depth <= 1)):
                    if it.get("content"):
                        st.text_area("Content", it["content"], height=220, label_visibility="collapsed")
                    if it.get("children"):
                        render_items(it["children"], depth + 1)
        render_items(tree, 0)
    else:
        st.subheader("Raw Pages")
        for p in raw_pages:
            with st.expander(f"Page {p['page']}", expanded=(len(raw_pages) <= 4)):
                st.text_area("Page", p["text"], height=300, label_visibility="collapsed")

    # Downloads
    st.download_button(
        "Download JSON (structured + pages)",
        data=json.dumps(payload, ensure_ascii=False, indent=2),
        file_name=(uploaded.name.rsplit(".", 1)[0] + ".json"),
    )

    flat_text = []
    if view_mode.startswith("Structured"):
        # structured-only txt export (titles then content)
        def walk(items, depth=0):
            for it in items:
                prefix = "#" * min(depth + 1, 6)
                flat_text.append(f"{prefix} {it['title']} [p.{it['page_start']}-{it['page_end']}]")
                if it.get("content"):
                    flat_text.append(it["content"])
                walk(it.get("children", []), depth + 1)
        walk(tree, 0)
    else:
        for p in raw_pages:
            if show_page_numbers:
                flat_text.append(f"[PAGE {p['page']}]")
            flat_text.append(p["text"])

    st.download_button(
        "Download .txt (current view)",
        data="\n\n".join(flat_text),
        file_name=(uploaded.name.rsplit(".", 1)[0] + ".txt"),
        mime="text/plain",
    )

else:
    st.info("Upload a PDF to begin.")