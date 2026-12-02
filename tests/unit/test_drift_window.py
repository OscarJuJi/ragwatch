"""Window statistics and the language classifier.

Constructed inputs and the golden set; no network.
"""

from pathlib import Path

import numpy as np
import pytest

from ragwatch.drift.cluster import js_divergence
from ragwatch.drift.language import (
    ENGLISH_STOPWORDS,
    MIN_SPANISH_RATIO,
    SPANISH_STOPWORDS,
    is_spanish,
    spanish_share,
    stopword_ratios,
)
from ragwatch.drift.reference import DriftReference
from ragwatch.drift.window import best_chunk_similarity, ood_rate, window_stats
from ragwatch.evaluation.dataset import load_golden

ROOT = Path(__file__).parents[2]

# Written for this check, not taken from the golden set: a handful of Spanish questions about the
# AI Act and the GDPR, one very short question, and one bare noun phrase without a question word.
SPANISH_QUESTIONS = [
    "¿Qué obligaciones tiene un proveedor de un sistema de IA de alto riesgo?",
    "¿Cuándo se considera que un sistema de IA es de alto riesgo?",
    "¿Puede un empleador usar sistemas de IA para detectar emociones de los trabajadores?",
    "¿Qué datos personales pueden tratarse para detectar sesgos en sistemas de alto riesgo?",
    "¿Cuál es el plazo para notificar una violación de datos personales a la autoridad de control?",
    "¿Qué derechos tiene un interesado según el RGPD?",
    "¿Qué es el RGPD?",
    "¿Qué sanciones prevé el Reglamento de IA por incumplimiento?",
    "¿Quién supervisa los modelos de IA de propósito general?",
    "¿Cuáles son las prácticas de IA prohibidas?",
    "¿Qué significa transparencia en la ley de inteligencia artificial?",
    "¿Cómo deben documentarse los datos de entrenamiento de un modelo?",
    "Obligaciones del responsable del tratamiento.",
    "¿Se aplica el reglamento a los sistemas usados solo en la defensa?",
    "¿Qué es un sandbox regulatorio?",
    "¿Cuándo debe un responsable realizar una evaluación de impacto?",
    "¿Qué información debe darse a las personas afectadas por un sistema de IA?",
    "¿Qué papel tienen las autoridades nacionales competentes?",
    "¿Qué debe hacer un importador antes de comercializar un sistema?",
    "¿Hay excepciones para la vigilancia biométrica en espacios públicos?",
]


def _reference(centroids, histogram, *, p5=0.5, smoothing=0.5):
    return DriftReference(
        centroids=np.asarray(centroids, dtype=np.float64),
        histogram=np.asarray(histogram, dtype=np.float64),
        p5=p5,
        smoothing=smoothing,
    )


def test_ood_rate_is_the_share_of_queries_below_p5():
    assert ood_rate(np.array([0.9, 0.8, 0.4, 0.3]), 0.45) == pytest.approx(0.5)
    assert ood_rate(np.array([0.45, 0.46]), 0.45) == pytest.approx(0.0)  # equal to p5: not below


def test_best_chunk_similarity_is_the_largest_cosine_over_the_chunks():
    chunks = np.array([[0.6, 0.8], [2.0, 0.0], [-3.0, 0.0]])  # not unit length: normalised first
    queries = np.array([[3.0, 0.0], [0.0, 1.0]])
    assert best_chunk_similarity(queries, chunks) == pytest.approx([1.0, 0.8])


def test_window_stats_reports_topic_divergence_ood_rate_and_spanish_share():
    reference = _reference([[1.0, 0.0], [0.0, 1.0]], [5.0, 5.0], p5=0.5)
    embeddings = np.array([[1.0, 0.0], [0.95, 0.05], [0.9, 0.1], [0.0, 1.0]])
    best_sims = np.array([0.9, 0.4, 0.3, 0.8])
    texts = [
        "What is GDPR?",
        "Which duties apply?",
        "What is an AI system?",
        "¿Qué es el RGPD?",
    ]
    stats = window_stats(embeddings, best_sims, texts, reference=reference)
    assert stats["n"] == 4
    assert stats["ood_rate"] == pytest.approx(0.5)
    assert stats["lang_es_share"] == pytest.approx(0.25)
    # Three questions fall in cluster 0 and one in cluster 1, against a 5/5 reference.
    expected = js_divergence(np.array([3.0, 1.0]), np.array([5.0, 5.0]), smoothing=0.5)
    assert stats["js_topic"] == pytest.approx(expected)


def test_window_stats_rejects_parts_of_different_lengths_and_empty_windows():
    reference = _reference([[1.0, 0.0], [0.0, 1.0]], [5.0, 5.0])
    with pytest.raises(ValueError, match="same length"):
        window_stats(np.eye(2), np.array([0.9]), ["a", "b"], reference=reference)
    with pytest.raises(ValueError, match="at least one"):
        window_stats(np.zeros((0, 2)), np.zeros(0), [], reference=reference)


def test_stopword_lists_are_disjoint_lowercase_and_accent_free():
    assert not ENGLISH_STOPWORDS & SPANISH_STOPWORDS
    for word in ENGLISH_STOPWORDS | SPANISH_STOPWORDS:
        assert word.isascii() and word.isalpha() and word.islower(), word


def test_short_questions_follow_their_stopwords():
    assert is_spanish("¿Qué es el RGPD?")
    assert not is_spanish("What is GDPR?")
    assert not is_spanish("Define high-risk.")  # no stopword at all: English by default
    assert is_spanish("Obligaciones del proveedor")


def test_spanish_needs_more_spanish_stopwords_than_english_and_a_minimum():
    one_in_ten = "el uno dos tres cuatro cinco seis siete ocho nueve"
    english, spanish = stopword_ratios(one_in_ten)
    assert english == 0.0 and spanish == pytest.approx(MIN_SPANISH_RATIO)
    assert not is_spanish(one_in_ten)  # equal to the minimum is not above it
    assert is_spanish("el uno dos tres cuatro cinco seis siete ocho")  # one in nine
    assert not is_spanish("the of el uno")  # more English stopwords than Spanish ones


def test_the_classifier_is_correct_on_the_spanish_sample():
    assert [text for text in SPANISH_QUESTIONS if not is_spanish(text)] == []


def test_every_golden_question_is_classified_as_english():
    golden = load_golden(ROOT / "eval" / "golden")
    assert [item.id for item in golden.questions if is_spanish(item.question)] == []


def test_spanish_share_of_a_window():
    assert spanish_share(["What is GDPR?", "¿Qué es el RGPD?"]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="at least one"):
        spanish_share([])
