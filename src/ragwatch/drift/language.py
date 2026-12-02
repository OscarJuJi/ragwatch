"""Is a query Spanish? A stopword-ratio check, numpy-free and offline (design §9).

The service answers English questions about EU law, and the reference queries are English, so
the language statistic of a window is the share of its queries that are Spanish.

A text is folded to lowercase ASCII (accents removed, other non-ASCII characters dropped) and
split into runs of letters. Its ratio for a language is the share of those words that are
stopwords of the language. It is Spanish when the Spanish ratio is above the English one and
above `MIN_SPANISH_RATIO`; a text with no stopword at all, such as "Define high-risk.", is
English by default.

Both lists hold only accent-free, lowercase words of two letters or more:
- A single letter is not a word of evidence: `a`, `o`, `e`, `u`, `y` and `i` are also the point
  labels of a legal reference, "Art. 6(1)(e)".
- A word that is a stopword of both languages counts for neither: `no`, `me`, `mi`, `he`, `son`,
  `era`, `sea`. The exception is `has`, which is English only: it is very common in English and
  rare in written Spanish.
- Numerals are not stopwords.

Scope. This is a stopword count, not a language identifier. Measured at reference 20c5b2a1300f:
- Spanish: all 20 Spanish questions of the unit tests are flagged. Of 20 further probes
  written without accents (noun phrases, chat style, English terms mixed in), 17 are flagged.
  The 3 that are not ("Transparencia", "Multas?", "Datos personales biometricos") hold no
  Spanish stopword, and a text without one is English by default.
- English: none of the 150 golden questions is flagged, and none of the 1,140 reference
  questions has a Spanish stopword. English sentences that quote Spanish ("de minimis",
  "EN 301 549", "el responsable del tratamiento") are not flagged, because their English
  stopwords outnumber the Spanish ones; place names such as Madrid and Barcelona hold no
  stopword.
- Other languages: one question each in French, Portuguese, Italian and Catalan was flagged
  as Spanish, because the languages share stopwords (`de`, `el`, `del`, `un`, `les`). One
  question in German was not.
- Links: the words of a URL count. An English sentence that holds a Spanish-path link
  ("https://www.aepd.es/es/derechos-y-deberes-de-los-ciudadanos") is flagged (Spanish 0.27
  against English 0.13), and so is a bare link to such a page.
An alert of `lang_es_share` therefore means that queries with Spanish or other Romance stopwords
arrived. A Spanish query with no Spanish stopword ("Transparencia"), or whose Spanish stopwords
make up no more than one word in ten, is not counted.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

# A text is Spanish only when more than this share of its words are Spanish stopwords (one in
# ten) and they outnumber the English ones. The two conditions guard different texts: a lone
# `de` in ten words or more with no English stopword is under the ratio, while an English
# sentence that quotes Spanish ("de minimis", "EN 301 549") has more English stopwords.
MIN_SPANISH_RATIO = 0.1

ENGLISH_STOPWORDS = frozenset(
    """
    about above after again against all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having her here hers herself him himself his how if in into is it its itself just
    may might more most must my myself nor not now of off on once only or other our ours ourselves
    out over own same shall she should so some such than that the their theirs them themselves
    then there these they this those through to too under until up very was we were what when
    where which while who whom why will with would you your yours yourself yourselves
    """.split()
)

SPANISH_STOPWORDS = frozenset(
    """
    al alguien algun alguna algunas alguno algunos ambos ante antes aqui asi aunque bajo cada como
    con contra cual cuales cualquier cualquiera cuando cuanto cuanta cuantos cuantas de debe
    deben deber del demas desde despues donde durante el ella ellas ello ellos en entonces entre
    es esa esas ese eso esos esta estaba estan estar estas este esto estos fue fueron ha haber
    habia hace hacen hacer hacia han hasta hay haya hayan hemos la las le les lo los luego mas
    mientras mis misma mismas mismo mismos mucha muchas mucho muchos muy nada nadie ni ningun
    ninguna ninguno nosotros nuestra nuestras nuestro nuestros nunca otra otras otro otros para
    pero poca pocas poco pocos poder por porque pues pueden puede que quien quienes se segun ser
    si siempre sido siendo sin sino sobre su sus tambien tampoco tan tanto tener tiene tienen toda
    todas todo todos tras tu tus un una unas unos usted ustedes varias varios ya yo
    """.split()
)

_WORD = re.compile(r"[a-z]+")


def _words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore")
    return _WORD.findall(folded.decode("ascii"))


def stopword_ratios(text: str) -> tuple[float, float]:
    """The share of the words of `text` that are English stopwords, and the share that are
    Spanish ones; `(0.0, 0.0)` for a text without words."""
    words = _words(text)
    if not words:
        return 0.0, 0.0
    english = sum(word in ENGLISH_STOPWORDS for word in words)
    spanish = sum(word in SPANISH_STOPWORDS for word in words)
    return english / len(words), spanish / len(words)


def is_spanish(text: str) -> bool:
    """Whether the Spanish stopwords of `text` outnumber its English ones and are more than
    `MIN_SPANISH_RATIO` of its words. The module docstring gives what this flags and what it
    misses."""
    english, spanish = stopword_ratios(text)
    return spanish > english and spanish > MIN_SPANISH_RATIO


def spanish_share(texts: Sequence[str]) -> float:
    """The share of `texts` that are Spanish."""
    if not texts:
        raise ValueError("the language share needs at least one text")
    return sum(is_spanish(text) for text in texts) / len(texts)
