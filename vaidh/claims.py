"""Conservative payment-assertion checks against verified, permitted source spans."""

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from vaidh.documents import Catalog
from vaidh.pdf import SourceSpan, extract_page
from vaidh.search import Corpus, Passage


_MONEY = r'(?:\bINR|\bRs\.?|₹)\s*(\d[\d,]*(?:\.\d{1,2})?)'
_DATE = re.compile(r'\b(?:\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|'
                   r'November|December)\s+\d{4}|\d{4}-\d{2}-\d{2})\b', re.IGNORECASE)
_NEGATION = re.compile(r'\b(?:not|never|denies|denied|disputes|disputed)\b', re.IGNORECASE)


@dataclass(frozen=True)
class Citation:
    document_id: str
    version_id: str = 'v1'
    page: int = 1
    start: int = 0
    end: int | None = None
    text_sha256: str | None = None
    quote: str | None = None

    @classmethod
    def from_dict(cls, row: dict) -> 'Citation':
        return cls(row['document_id'], row.get('version_id', 'v1'), row.get('page', 1),
                   row.get('offset_start', 0), row.get('offset_end'), row.get('text_sha256'), row.get('exact_text'))


@dataclass(frozen=True)
class Check:
    status: str
    reason: str
    code: str
    source: SourceSpan | Passage | None = None


def _normalized(text: str) -> tuple[str, list[int]]:
    normalized, positions = [], []
    for i, char in enumerate(text):
        for item in unicodedata.normalize('NFKC', char):
            if item.isspace():
                if not normalized or normalized[-1] == ' ':
                    continue
                item = ' '
            normalized.append(item)
            positions.append(i)
    while normalized and normalized[-1] == ' ':
        normalized.pop()
        positions.pop()
    return ''.join(normalized), positions


def verified_bounds(text: str, citation: Citation) -> tuple[int, int]:
    end = len(text) if citation.end is None else citation.end
    quote = _normalized(citation.quote)[0] if citation.quote is not None else None
    if 0 <= citation.start < end <= len(text):
        if quote is None or _normalized(text[citation.start:end])[0] == quote:
            return citation.start, end
    # Supplied PDF offsets use another extractor. Realign a unique quote against the actual source,
    # preserving its original Unicode offsets; never use the provided quote as evidence on its own.
    if quote:
        native, positions = _normalized(text)
        index = native.find(quote)
        if index >= 0 and native.find(quote, index + 1) < 0:
            return positions[index], positions[index + len(quote) - 1] + 1
    raise ValueError('The citation does not identify a unique matching passage in this source version.')


def resolve(catalog: Catalog, corpus: Corpus | None, matter: str | None, citation: Citation):
    candidates = [doc for key, doc in catalog.documents.items()
                  if key.document_id == citation.document_id and key.version == citation.version_id]
    if candidates:
        if len(candidates) != 1:
            raise ValueError('The document identity is ambiguous.')
        document = catalog.get(candidates[0].key, matter)  # Permission check precedes extraction.
        if citation.page not in document.pages:
            raise ValueError('The cited page is unavailable.')
        page = extract_page(document, citation.page, 'Native')
        start, end = verified_bounds(page.text, citation)
        return SourceSpan(page, start, end), document.filename.lower()
    if corpus is not None and citation.document_id in corpus.records:
        record = corpus.records[citation.document_id]
        if not citation.text_sha256 or citation.text_sha256 != record.text_sha256:
            raise ValueError('A public citation needs the exact corpus text hash.')
        start, end = verified_bounds(record.text, citation)
        return Passage(record, start, end), 'public'
    raise ValueError('The cited document and version are unavailable.')


def _dates(text: str) -> set[str]:
    result = set()
    for match in _DATE.finditer(text):
        value = ' '.join(match.group().split())
        try:
            parsed = datetime.strptime(value, '%Y-%m-%d' if '-' in value else '%d %B %Y')
        except ValueError:
            continue
        result.add(parsed.date().isoformat())
    return result


def _amounts(text: str) -> set[Decimal]:
    return {Decimal(match[1].replace(',', '')) for match in re.finditer(_MONEY, text, re.IGNORECASE)}


def _payments(text: str) -> set[tuple[Decimal, str]]:
    result = set()
    patterns = (
        rf'\b(?P<verb>paid|received)\s+(?:only\s+)?{_MONEY}',
        rf'{_MONEY}\s+(?:(?:was|is|has been|had been)\s+)?(?P<verb>paid|received|remains?\s+unpaid)\b',
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            number = next(group for group in match.groups() if group and re.fullmatch(r'\d[\d,]*(?:\.\d{1,2})?', group))
            verb = 'unpaid' if 'unpaid' in match['verb'].lower() else match['verb'].lower()
            result.add((Decimal(number.replace(',', '')), verb))
    return result


def assess(claim: str, source: SourceSpan | Passage, source_kind: str) -> Check:
    text = _normalized(source.text)[0]
    claim = _normalized(claim)[0]
    if not claim.strip():
        return Check('needs review', 'Enter a statement to check.', 'empty_claim', source)
    if len(claim) > 2000:
        return Check('needs review', 'This checker handles short payment assertions.', 'claim_too_long', source)
    if source_kind != 'public' and re.search(r'\bcourt\s+(?:found|held|ruled|established|determined)\b', claim, re.IGNORECASE):
        return Check('unsupported', 'A party document does not establish a court finding.', 'wrong_attribution', source)
    if re.search(r'\b(?:parties|both sides)\s+agree\b', claim, re.IGNORECASE):
        return Check('unsupported', 'This single party passage does not establish agreement by both sides.', 'agreement_not_established', source)
    money, dates = _amounts(claim), _dates(claim)
    if any(not _dates(match.group()) for match in _DATE.finditer(claim)):
        return Check('needs review', 'The statement contains an invalid calendar date.', 'invalid_date', source)
    if source_kind == 'public' and money and re.search(r'\b(?:paid|received|payment)\b', claim, re.IGNORECASE):
        return Check('unsupported', 'A public legal authority alone does not establish this private payment.', 'authority_not_payment_evidence', source)
    if money - _amounts(text):
        return Check('unsupported', 'The cited passage does not state the claimed payment amount.', 'amount_mismatch', source)
    if dates - _dates(text):
        return Check('unsupported', 'The claimed date is missing from or differs from the cited passage.', 'date_mismatch', source)
    if bool(_NEGATION.search(claim)) != bool(_NEGATION.search(text)):
        return Check('unsupported', 'The passage does not support the statement with the claimed polarity.', 'polarity_mismatch', source)
    if re.search(r'\bonly\b', claim, re.IGNORECASE) and not re.search(r'\bonly\b', text, re.IGNORECASE):
        return Check('unsupported', 'The passage does not establish the limiting word “only”.', 'qualification_not_established', source)
    attribution = re.search(r'\b(?:petition(?:er)?|reply|response|respondent|note|document)\b[^.]{0,35}\b'
                            r'(?:says?|states?|asserts?|claims?|reports?)\b', claim, re.IGNORECASE)
    if source_kind != 'public' and not attribution:
        return Check('unsupported', 'A party assertion does not independently establish that payment occurred.', 'assertion_not_proof', source)
    if attribution:
        named = attribution.group().lower()
        if (('petition' in named and 'petition' not in source_kind)
                or (any(word in named for word in ('reply', 'response', 'respondent'))
                    and not any(word in source_kind for word in ('response', 'reply')))):
            return Check('unsupported', 'The cited document is not the party account named in the claim.', 'wrong_party_source', source)
    claimed_payments = _payments(claim)
    if money and claimed_payments and not claimed_payments <= _payments(text):
        return Check('unsupported', 'The amount is not connected to the claimed paid/received status in this passage.', 'payment_relation_mismatch', source)
    if attribution and money and claimed_payments and not _NEGATION.search(claim):
        if re.search(r'\b(?:if|would|could|might|may|possibly)\b', _DATE.sub('', text), re.IGNORECASE):
            return Check('needs review', 'The cited assertion is conditional or uncertain.', 'conditional_evidence', source)
        remainder = _DATE.sub('', re.sub(_MONEY, '', claim, flags=re.IGNORECASE))
        remainder = remainder.replace(attribution.group(), '')
        filler = set('the that only was is has had been it paid received on in a an and to by'.split())
        extra = set(re.findall(r'[a-z]+', remainder.lower())) - filler
        if extra - set(re.findall(r'[a-z]+', text.lower())):
            return Check('needs review', 'The statement adds details that these payment rules cannot verify.', 'additional_details', source)
        if len(_dates(text)) > 1:
            return Check('needs review', 'Several dates appear; the payment-date association needs review.', 'ambiguous_date', source)
        return Check('supported', 'The verified passage supports this attributed party payment assertion; it does not prove payment.',
                     'party_assertion_supported', source)
    return Check('needs review', 'This rule-based checker cannot establish the full meaning of this statement.', 'outside_rule_coverage', source)


def check_claim(claim: str, catalog: Catalog, corpus: Corpus | None, matter: str | None, citation: Citation) -> Check:
    try:
        source, kind = resolve(catalog, corpus, matter, citation)
    except PermissionError:
        return Check('unsupported', 'The source is outside the selected matter; its private text was not opened.', 'wrong_matter')
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        return Check('needs review', f'The cited source could not be verified: {type(error).__name__}.', 'source_unavailable')
    return assess(claim, source, kind)
