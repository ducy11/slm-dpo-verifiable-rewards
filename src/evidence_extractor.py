"""
Evidence extraction for Verifiable Rewards.

Why this module exists
----------------------
``VerifiableRewardVerifier`` expects every item to carry ``knowledge_facts``,
``verified_aliases`` and ``candidate_responses``. The shipped datasets contain
**none** of those fields, so the verifier was never exercised by the real
pipeline. This module closes that gap by deriving a *checkable* evidence set
for each QA item **from the context passage alone** -- no external knowledge
base, no LLM judge, fully deterministic and reproducible.

Produced per item:

``verified_aliases``
    Surface forms of the gold answer supported by the context (exact span +
    normalised/case variants + numeric variants).

``knowledge_facts``
    ``(subject, relation, object)`` triples mined from the *evidence
    sentence(s)* -- the passage sentence(s) containing the gold answer.
    ``object`` is a content term of that sentence, which turns the existing
    ``fact_score`` (share of facts matched) into a graded measure of
    **evidence coverage**.

Answerable vs. impossible
-------------------------
Both polarities answer the same verifiable question -- *"is the response
supported by the passage?"*:

* answerable : the response must **cover** the required evidence
               -> ``fact_score`` = evidence coverage.
* impossible : the response must **not assert** what the passage fails to
               support -> ``groundedness`` = 1 - share of candidate content
               terms absent from the passage. A refusal string carries no
               content terms (1.0); a hallucinated guess inventing entities
               scores near 0.

Keeping both on the same [0, 1] scale matters because the reward *margin* is
later used as a per-sample DPO weight (``src/vr_dpo_trainer.py``); without it,
impossible pairs would systematically get smaller margins than answerable ones.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Language resources
# ---------------------------------------------------------------------------

#: Canonical refusal string per language. Must match the system prompts used
#: when the DPO data was generated (scripts/generate_*_dpo.py).
REFUSAL_TEXT = {
    "vi": "không có thông tin",
    "en": "no information available",
    "zh": "没有相关信息",
}

#: Sentence terminators, incl. full-width CJK punctuation.
_SENT_END = re.compile(r"[.!?;:\n。！？；]+")

_WORD = re.compile(r"[^\s]+")

_PUNCT = re.compile(
    r"[\s\.,;:!?\-_/\\\|@#$%^&*\(\)\[\]\{\}<>'\"`~\u200b-\u200f\ufeff"
    r"\u3000-\u303f\uff00-\uffef]+"
)

#: CJK Unified Ideographs range, used for Chinese detection / bigrams.
_CJK_LO, _CJK_HI = "\u4e00", "\u9fff"

#: Function words dropped before building content terms. Deliberately compact:
#: the aim is to keep *informative* tokens, not to be a full stopword lexicon.
STOPWORDS: Dict[str, Set[str]] = {
    "en": set("""a an the and or but if then else than that this these those of in on at to for from
by with without is are was were be been being am do does did done has have had having will would can
could shall should may might must not no nor so such too very just also there here it its as he she
they them his her their we us our you your i me my who whom what when where why how which all any
some many much more most other another each few both own same about into over under up down out off
again once only""".split()),
    "vi": set("""và của là trong cho với các một những này đó được không đã sẽ có trên dưới từ đến vào
ra tại về hoặc nhưng nếu vì nên khi mà thì còn cũng rất vừa mới phải bị sự việc họ ông bà nó chúng tôi
bạn ai gì nào sao đâu bao cả mỗi mọi nhiều ít hơn nhất khác cùng theo như giống bằng để nhằm khỏi ngoài
giữa qua suốt do bởi thế vậy""".split()),
    "zh": set("""的 了 是 在 和 有 我 你 他 她 它 们 这 那 就 都 而 及 与 或 也 到 说 要 会 能 可以 没有
什么 怎么 一个 上 下 中 为 以 对 从 被 把 让 向 于 但 但是 因为 所以 如果 虽然 然而 已经 还 又 很 更 最
并 并且 以及 或者 而且 不过 只是 就是 不是 没 呢 吗 吧 啊 呀 哦 嗯""".split()),
}


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace.

    Diacritics are **kept** (they are phonemic in Vietnamese); we only fix the
    Unicode form so pre-composed and decomposed text compare equal.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text)).lower().strip()
    return re.sub(r"\s+", " ", text)


def strip_accents(text: str) -> str:
    """Remove diacritics -- used only for *fuzzy alias matching*, never for scoring."""
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def is_cjk(ch: str) -> bool:
    return _CJK_LO <= ch <= _CJK_HI


def detect_language(text: str) -> str:
    """Return ``'vi' | 'en' | 'zh'``.

    Mirrors ``scripts/train_lora_moe.detect_language`` so that data generation
    and MoE routing stay consistent.
    """
    if not text:
        return "en"
    if sum(1 for c in text if is_cjk(c)) > 5:
        return "zh"
    vi_chars = set(
        "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    )
    low = text.lower()
    if sum(1 for c in low if c in vi_chars) > 5:
        return "vi"
    if any(kw in low for kw in ("đoạn văn", "câu hỏi", "không có thông tin")):
        return "vi"
    return "en"


def split_sentences(text: str) -> List[str]:
    """Split a passage into sentences (handles Latin and CJK terminators)."""
    if not text:
        return []
    return [p.strip() for p in _SENT_END.split(text) if p and p.strip()]


def tokenize(text: str, lang: str) -> List[str]:
    """Tokenise into scoring units.

    Vietnamese/English are whitespace-delimited. Chinese is not, so we use
    **character bigrams** -- a standard segmenter-free approximation that keeps
    ``fact_score`` meaningful for DuReader.
    """
    if not text:
        return []
    text = normalize(text)
    if lang == "zh":
        chars = [c for c in text if is_cjk(c)]
        if len(chars) < 2:
            return chars
        return [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return _WORD.findall(text)


def content_terms(text: str, lang: str, min_len: int = 2) -> List[str]:
    """Informative terms of ``text``: stopwords, punctuation and noise removed.

    Order is preserved and duplicates dropped, giving a stable (deterministic)
    representation of a passage's content.
    """
    stops = STOPWORDS.get(lang, set())
    out: List[str] = []
    seen: Set[str] = set()
    for raw in tokenize(text, lang):
        tok = _PUNCT.sub("", raw)
        if not tok:
            continue
        if lang == "zh":
            if len(tok) < 2 or tok in stops:
                continue
        else:
            if len(tok) < min_len or tok in stops:
                continue
            if not re.search(r"[0-9a-zà-ỹ]", tok):
                continue
        if tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


# ---------------------------------------------------------------------------
# Evidence mining
# ---------------------------------------------------------------------------

#: Refusal surface forms accepted as a valid abstention (per language).
REFUSAL_VARIANTS: Dict[str, List[str]] = {
    "vi": [
        "không có thông tin",
        "không có thông tin để trả lời",
        "không có thông tin trong đoạn văn",
        "đoạn văn không chứa thông tin",
        "không tìm thấy thông tin",
    ],
    "en": [
        "no information available",
        "there is no information",
        "the passage does not contain",
        "no information is available",
        "cannot be answered from the passage",
        "unanswerable",
    ],
    "zh": [
        "没有相关信息",
        "文章中没有",
        "没有提供相关信息",
        "无法回答",
    ],
}

_NUM_SEP = re.compile(r"(?<=\d)[\.,\s](?=\d{3}\b)")


def _numeric_variants(answer: str) -> List[str]:
    """Add thousands-separator variants so ``1,000`` and ``1000`` both verify."""
    out: List[str] = []
    compact = _NUM_SEP.sub("", answer)
    if compact != answer:
        out.append(compact)
    if re.search(r"\d", answer):
        out.append(re.sub(r"[^\d\w]", "", answer))
    return [o for o in out if o and o != answer]


def find_evidence_sentences(
    context: str, answer: str, lang: str, question: str = ""
) -> List[str]:
    """Return the passage sentence(s) that support ``answer``.

    Falls back to the sentence with the largest question-term overlap, then to
    the first sentence, so an evidence set always exists.
    """
    sentences = split_sentences(context)
    if not sentences:
        return []
    if not answer:
        return sentences[:1]

    ans_n = normalize(answer)
    ans_flat = strip_accents(ans_n)
    hits = [
        s for s in sentences
        if ans_n and (ans_n in normalize(s) or ans_flat in strip_accents(normalize(s)))
    ]
    if hits:
        return hits

    probe = set(content_terms(f"{question} {answer}", lang))
    if probe:
        best: List[str] = []
        best_score = -1.0
        for s in sentences:
            score = float(len(probe & set(content_terms(s, lang))))
            if score > best_score:
                best, best_score = [s], score
        if best_score > 0:
            return best
    return sentences[:1]


def extract_aliases(answer: str, context: str, lang: str) -> List[str]:
    """Surface forms of the gold answer that are supported by the context.

    Only forms that actually occur in the passage are kept -- that is what makes
    the alias set *verifiable* rather than a hand-written list.
    """
    if not answer:
        return []
    ans = normalize(answer).strip(" .,;:!?\"'()[]{}")
    if not ans:
        return []

    aliases: List[str] = [ans]
    ctx_n = normalize(context)
    ctx_flat = strip_accents(ctx_n)

    for m in re.finditer(re.escape((answer or "").strip()), context or "", re.IGNORECASE):
        surf = normalize(m.group(0))
        if surf and surf not in aliases:
            aliases.append(surf)

    for var in _numeric_variants(ans):
        if normalize(var) in ctx_n or strip_accents(normalize(var)) in ctx_flat:
            if var not in aliases:
                aliases.append(var)
    return aliases


def extract_facts(
    context: str,
    answer: str,
    lang: str,
    question: str = "",
    max_facts: int = 10,
) -> List[Dict[str, str]]:
    """Mine ``(subject, relation, object)`` triples that a correct response must support.

    The first triple is the core assertion ``subject <relation> answer``; the
    rest decompose the gold answer into its own content terms. ``fact_score``
    (share of these objects found in the candidate) is therefore a graded
    **answer-fact recall**: the exact span scores 1.0, a partial answer scores
    fractionally, an invented entity scores 0.0.

    Evidence-sentence co-occurrence terms are deliberately *not* scored. Doing
    so would penalise a correct short span for not repeating the rest of the
    sentence, inverting the reward towards verbose candidates.
    """
    ev_sents = find_evidence_sentences(context, answer, lang, question)
    if not ev_sents:
        return []
    sent = ev_sents[0]
    sent_n = normalize(sent)
    ans_n = normalize(answer).strip()

    pos = sent_n.find(ans_n) if ans_n else -1
    if pos < 0 and ans_n:
        pos = strip_accents(sent_n).find(strip_accents(ans_n))

    subject, relation = "", "is"
    if pos > 0:
        before = sent_n[:pos].strip()
        b_terms = content_terms(before, lang)
        if b_terms:
            subject = " ".join(b_terms[:3])
        tail = before[len(subject):].strip() if subject else before
        relation = tail[:40].strip(" ,;:-") or "is"
    if not subject:
        q_terms = content_terms(question, lang)
        subject = " ".join(q_terms[:3]) if q_terms else sent_n[:30]

    facts: List[Dict[str, str]] = []
    if ans_n:
        facts.append({"subject": subject, "relation": relation, "object": ans_n})
        for term in content_terms(ans_n, lang):
            if len(facts) >= max_facts:
                break
            facts.append(
                {"subject": subject, "relation": "answer_part", "object": term}
            )
    return facts


def groundedness(candidate: str, context_terms: Sequence[str], lang: str) -> float:
    """Share of a candidate's content terms that the passage actually supports.

    Used for *impossible* questions: a refusal carries no content terms (1.0),
    while a hallucinated guess inventing entities scores near 0. It is checkable
    against the passage, hence "verifiable".
    """
    cand_terms = content_terms(candidate, lang)
    if not cand_terms:
        return 1.0
    ctx = set(context_terms)
    if not ctx:
        return 0.0
    supported = sum(1 for t in cand_terms if t in ctx)
    return supported / len(cand_terms)


def is_refusal(candidate: str, lang: str) -> bool:
    """Detect an abstention response (exact + accent-insensitive + CJK)."""
    cand = normalize(candidate)
    if not cand:
        return False
    variants = list(REFUSAL_VARIANTS.get(lang, []))
    if REFUSAL_TEXT.get(lang):
        variants.append(REFUSAL_TEXT[lang])
    cand_flat = strip_accents(cand)
    for v in variants:
        v = normalize(v)
        if not v:
            continue
        if v in cand or strip_accents(v) in cand_flat:
            return True
    return False


def build_evidence(
    context: str,
    question: str,
    answer: str,
    is_impossible: bool,
    lang: Optional[str] = None,
    max_facts: int = 10,
) -> Dict[str, Any]:
    """Build the full verifiable evidence record for one QA item.

    For answerable questions the evidence is ``aliases`` + ``knowledge_facts``.
    For impossible questions there is no gold span, so the evidence is the set
    of accepted refusal forms plus the passage's own content terms (used by
    :func:`groundedness` to penalise unsupported assertions).
    """
    if lang is None:
        lang = detect_language(f"{context}\n{question}")

    if is_impossible:
        refusal = REFUSAL_TEXT.get(lang, "")
        aliases = [refusal] if refusal else []
        aliases += [v for v in REFUSAL_VARIANTS.get(lang, []) if v not in aliases]
        return {
            "lang": lang,
            "is_impossible": True,
            "verified_aliases": aliases,
            "knowledge_facts": [],
            "context_terms": content_terms(context, lang),
            "refusal_text": refusal,
        }

    return {
        "lang": lang,
        "is_impossible": False,
        "verified_aliases": extract_aliases(answer, context, lang),
        "knowledge_facts": extract_facts(context, answer, lang, question, max_facts),
        "context_terms": content_terms(context, lang),
        "refusal_text": REFUSAL_TEXT.get(lang, ""),
    }


