"""Source-linked entity and payment extraction from page text."""

import re
from dataclasses import dataclass
from datetime import date, datetime

from vaidh.pdf import PageText, SourceSpan


_NUMBER = r'\d+(?:,\d+)*(?:\.\d{1,2})?'
_CURRENCY = r'(?:(?:\bINR|\bRs\.?|रु\.?|₹)\s*)'
_AMOUNT = rf'{_CURRENCY}(?P<amount>{_NUMBER})'
_MONTH = (
    r'January|February|March|April|May|June|July|August|September|October|November|December|'
    r'जनवरी|फ़रवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|सितम्बर|अक्टूबर|नवंबर|नवम्बर|दिसंबर|दिसम्बर'
)
_DATE = rf'(?<!\w)(?:\d{{1,2}}\s+(?:{_MONTH})\s+\d{{4}}|\d{{4}}-\d{{2}}-\d{{2}})(?!\w)'
_SENTENCE = re.compile(r'\S.*?(?:[.!?।](?=\s|$)|\Z)', re.DOTALL)

_ENTITY_PATTERNS = {
    'Amount': re.compile(_AMOUNT, re.IGNORECASE),
    'Date': re.compile(_DATE, re.IGNORECASE),
    'Legal reference': re.compile(
        r'(?<!\w)(?:Section\s+\d+[A-Za-z]?(?:\(\d+\))?|धारा\s+\d+|'
        r'(?:Indian Contract|Arbitration and Conciliation|Limitation) Act(?:,?\s+\d{4})?)',
        re.IGNORECASE,
    ),
    'Name / organization': re.compile(
        r'\b([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){1,4})(?=\s+(?:claims|responds|has|says|states|submits)\b)'
    ),
}

_PAYMENT = re.compile(
    rf'\b(?:received|paid)\s+(?P<only>only\s+)?{_AMOUNT}'
    rf'|{_CURRENCY}(?P<before>{_NUMBER})\s+(?:was|has been)\s+(?:paid|received)\b',
    re.IGNORECASE,
)
_NEGATED = re.compile(r'\b(?:not|never|denies|no evidence)\b', re.IGNORECASE)
_FULL = re.compile(
    r'\b(?:payment\s+(?:was\s+)?completed\s+in\s+full|paid\s+in\s+full|fully\s+(?:paid|settled))\b',
    re.IGNORECASE,
)
_PARTIAL = re.compile(r'\b(?:partially\s+paid|remains?\s+unpaid)\b', re.IGNORECASE)
_MISSING_DATE = re.compile(
    r'\b(?:does not state\s+the\s+date|(?:payment|receipt)\s+date\s+is\s+(?:missing|not\s+(?:recorded|stated)))\b',
    re.IGNORECASE,
)
_PAID_ON = re.compile(rf'^\s+on\s+(?P<date>{_DATE})', re.IGNORECASE)


@dataclass(frozen=True)
class Entity:
    label: str
    source: SourceSpan


@dataclass(frozen=True)
class Field:
    value: str | None = None
    source: SourceSpan | None = None


@dataclass(frozen=True)
class Payment:
    status: Field
    amount: Field
    date: Field


def entities(page: PageText) -> list[Entity]:
    found = [
        Entity(label, SourceSpan(page, match.start(), match.end()))
        for label, pattern in _ENTITY_PATTERNS.items()
        for match in pattern.finditer(page.text)
    ]
    return sorted(found, key=lambda entity: entity.source.start)


def _parse_date(value: str) -> date | None:
    try:
        if '-' in value:
            return date.fromisoformat(value)
        return datetime.strptime(' '.join(value.split()), '%d %B %Y').date()
    except ValueError:
        return None


def payment_claim(page: PageText) -> Payment:
    status, amount, payment_date = Field(), Field(), Field()
    missing_date = Field()
    for sentence in _SENTENCE.finditer(page.text):
        text = sentence.group()
        source = SourceSpan(page, sentence.start(), sentence.end())
        if _MISSING_DATE.search(text):
            missing_date = Field(source=source)
        if _NEGATED.search(text):
            continue
        if _FULL.search(text):
            status = Field('Full payment asserted', source)
        elif _PARTIAL.search(text):
            status = Field('Partial payment asserted', source)
        match = _PAYMENT.search(text)
        if match is None or amount.value is not None:
            continue
        number = match['amount'] or match['before']
        amount = Field(f'INR {number}', source)
        if match['only']:
            status = Field('Partial payment asserted', source)
        date_match = _PAID_ON.match(text[match.end():])
        if date_match and (parsed := _parse_date(date_match['date'])) is not None:
            payment_date = Field(parsed.strftime('%d %B %Y').lstrip('0'), source)
    return Payment(status, amount, payment_date if payment_date.value else missing_date)
