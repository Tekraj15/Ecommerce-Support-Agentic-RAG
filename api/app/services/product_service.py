import re

from api.utils.mock_data import PRODUCTS

_STOPWORDS = frozenset(
    "a an and any are available be can check do does for have i in is it me my of on one ones or "
    "please pls stock still the there to u what when will with you your".split()
)


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS}


def _starts_at_a_word(q: str, name: str) -> bool:
    """Whether q appears in the name from the start of a word: "headphone" does in "Noise-Cancelling
    Headphones", "phones" does not (a customer asking for phones doesn't want headphones)."""
    words = re.findall(r"[a-z0-9]+", name.lower())
    return any("".join(words[i:]).startswith(q) for i in range(len(words)))


def resolve_product_name(query: str) -> str | None:
    """Map free text ("the galaxy", "noise canceling headphones", a whole message) to a catalogue name.

    Tries, in order: exact match ignoring case and punctuation; a catalogue name contained in the
    query; the query found in exactly one name, from the start of a word; the unique best word
    overlap. Returns None when nothing matches or the match is ambiguous.
    """
    q = _compact(query)
    if not q:
        return None
    by_compact = {_compact(name): name for name in PRODUCTS}
    if q in by_compact:
        return by_compact[q]
    contained = [name for c, name in by_compact.items() if c in q]
    if len(contained) == 1:
        return contained[0]
    containing = [name for name in PRODUCTS if _starts_at_a_word(q, name)]
    if len(containing) == 1:
        return containing[0]
    q_tokens = _tokens(query)
    scores = {name: len(q_tokens & _tokens(name)) for name in PRODUCTS}
    best = max(scores.values(), default=0)
    winners = [name for name, score in scores.items() if score == best]
    return winners[0] if best > 0 and len(winners) == 1 else None


def get_product_stock(product_name: str) -> dict:
    """Stock for a product, matched leniently against the catalogue (see resolve_product_name)."""
    name = resolve_product_name(product_name)
    product = PRODUCTS.get(name, {}) if name else {}
    return {
        "product_name": name,
        "stock": product.get("stock", "Not found"),
        "restock_date": product.get("restock_date", "N/A"),
    }
