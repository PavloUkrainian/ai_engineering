"""
Детерміновані scoring-функції для автоматизованої оцінки RAG-відповідей.
Реалізує:
1. CitationScorer: строга верифікація цитування першоджерел за точним ідентифікатором чанка (`chunk_id`), із підтримкою зворотного зіставлення `expected_sources` для unit-тестів.
2. KeyFactsScorer: наявність обов'язкових ключових фактів, цифр та вимог.
3. RefusalScorer: точність відмов для unanswerable запитань та відсутність хибних відмов.
4. FaithfulnessScorer: строга перевірка заземлення цитованих `chunk_id` у фактично вилученому контексті (`retrieved_chunk_ids`) + числове заземлення.
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from src.rag_pipeline import RAGResponse, Citation, CHUNK_ID_PATTERN


class CitationScorer:
    """Оцінює точність цитування першоджерел переважно за точним `chunk_id`."""

    @staticmethod
    def score(
        response: RAGResponse,
        expected_sources: List[str],
        is_unanswerable: bool,
        expected_chunk_ids: Optional[List[str]] = None,
    ) -> float:
        if is_unanswerable:
            return 1.0 if not response.citations or response.is_refusal else 0.0

        if not response.citations:
            return 0.0

        # 1. Пріоритетна строга перевірка за точним chunk_id (якщо в тестсеті задано expected_chunk_ids)
        if expected_chunk_ids:
            exp_cids = {cid.strip().lower() for cid in expected_chunk_ids if cid.strip()}
            cited_cids = {
                c.chunk_id.strip().lower()
                for c in response.citations
                if c.chunk_id and c.chunk_id.strip()
            }
            if exp_cids and cited_cids:
                # Перевіряємо: 1) чи процитовано хоча б один цільовий еталонний чанк;
                # 2) яка частка процитованих chunk_id реально належить до вилучених у контексті чанків (відсутність галюцинованих ID)
                target_hit = 1.0 if (cited_cids & exp_cids) else 0.0
                if response.retrieved_chunk_ids:
                    retrieved_set = {rc.lower() for rc in response.retrieved_chunk_ids}
                    valid_precision = sum(1 for c in cited_cids if c in retrieved_set) / len(cited_cids)
                else:
                    valid_precision = 1.0
                return round(target_hit * valid_precision, 3)
            # Якщо expected_chunk_ids задано, але модель взагалі не процитувала жодного chunk_id — 0.0 (жодних нечітких вгадувань за словом!)
            if exp_cids and not cited_cids:
                return 0.0

        if not expected_sources:
            return 1.0

        # 2. Fallback для unit-тестів із ручними об'єктами Citation(doc_title=..., section_title=...) без expected_chunk_ids
        matched = 0
        for exp in expected_sources:
            exp_lower = exp.strip().lower()
            for cit in response.citations:
                if (
                    (cit.chunk_id and exp_lower == cit.chunk_id.lower())
                    or exp_lower in cit.doc_title.lower()
                    or exp_lower in cit.section_title.lower()
                ):
                    matched += 1
                    break

        return min(1.0, matched / max(1, len(expected_sources)))


class KeyFactsScorer:
    """Оцінює наявність ключових фактів, цифр та слів у відповіді."""

    @staticmethod
    def score(response: RAGResponse, key_facts: List[str], is_unanswerable: bool) -> float:
        if is_unanswerable:
            return 1.0 if response.is_refusal else 0.0

        if not key_facts:
            return 1.0

        answer_lower = response.answer.lower()
        # Нормалізація пробілів у числах (наприклад, "5 000" / "5,000" / "5000")
        answer_compact_nums = re.sub(r'(?<=\d)[\s,\u00a0](?=\d{3}\b)', '', answer_lower)
        matches = 0
        for fact in key_facts:
            fact_lower = fact.lower().strip()
            fact_compact = re.sub(r'(?<=\d)[\s,\u00a0](?=\d{3}\b)', '', fact_lower)
            if fact_lower in answer_lower or fact_compact in answer_compact_nums:
                matches += 1

        return matches / len(key_facts)


class RefusalScorer:
    """Оцінює точність спрацьовування механізму «Не знаю»."""

    @staticmethod
    def score(response: RAGResponse, is_unanswerable: bool) -> float:
        if is_unanswerable:
            return 1.0 if response.is_refusal else 0.0
        else:
            return 1.0 if not response.is_refusal else 0.0


class FaithfulnessScorer:
    """
    Оцінює рівень обґрунтованості (Faithfulness) тверджень відповіді наданим контекстом:
    1. Для відмов («не знаю») — 1.0 (галюцинацій немає).
    2. Для змістовних відповідей:
       - Наявність inline-посилань (`[chunk_id]` або `[Документ, Розділ]`) безпосередньо в тілі відповіді.
       - Строга перевірка `chunk_id`: кожен процитований `chunk_id` зобов'язаний точно входити до множини чанків, переданих у контекст (`retrieved_chunk_ids` або `CHUNK_ID:` у `context_text`). Вигаданий `chunk_id` -> 0 балів за цю цитату (без нечіткого пошуку за окремим словом назви!).
       - Числове заземлення: перевірка, що всі кількісні пороги/числа з тіла відповіді присутні в контексті.
    """

    @staticmethod
    def score(response: RAGResponse, context_text: str) -> float:
        if response.is_refusal:
            return 1.0

        answer = response.answer.strip()
        if not answer:
            return 0.0

        # Вирізаємо підсумковий блок "Джерела:" для аналізу тіла відповіді
        clean_body = re.split(r'(?i)\n*джерела:\s*', answer)[0].strip()

        # 1. Наявність inline-посилань у тілі відповіді ([chunk_id] або [Документ, Розділ])
        has_inline_chunk_id = bool(re.search(r'\[[^\]\n]*\b[a-z0-9][a-z0-9_]*_(?:ch|fixed_)\d{3}\b[^\]\n]*\]', clean_body, re.I))
        has_inline_pair = bool(re.search(r'\[([^\]\n]+?),\s*([^\]\n]+?)\]', clean_body))
        has_inline_citations = has_inline_chunk_id or has_inline_pair
        body_citation_score = 1.0 if has_inline_citations else (0.5 if response.citations else 0.0)

        # 2. Строга валідність цитат відносно наданого контексту (за точним chunk_id, а не збігом окремого слова)
        context_chunk_ids = {m.lower() for m in CHUNK_ID_PATTERN.findall(context_text or "")}
        if response.retrieved_chunk_ids:
            context_chunk_ids |= {cid.lower() for cid in response.retrieved_chunk_ids}

        if response.citations:
            context_lower = (context_text or "").lower()
            valid_cits = 0
            for cit in response.citations:
                if cit.chunk_id:
                    if cit.chunk_id.lower() in context_chunk_ids:
                        valid_cits += 1
                else:
                    # Якщо chunk_id не задано (legacy unit-тест), вимагаємо точного входження повної назви документа в контекст (а не одного випадкового слова!)
                    doc_norm = cit.doc_title.strip().lower()
                    if doc_norm and len(doc_norm) >= 4 and doc_norm in context_lower:
                        valid_cits += 1
            citation_grounding = valid_cits / len(response.citations)
        else:
            citation_grounding = 0.0

        # 3. Числове заземлення (ігноруємо числа всередині самих ідентифікаторів chunk_id типу ch001 / doc9303)
        body_without_cids = CHUNK_ID_PATTERN.sub(" ", clean_body)
        numbers = set(re.findall(r'\b\d+(?:[\.,]\d+)?\b', body_without_cids))
        meaningful_numbers = {n for n in numbers if len(n) > 1 or n in ["7", "3", "1", "2", "4", "5"]}

        if meaningful_numbers and context_text:
            ctx_norm_nums = re.sub(r'(?<=\d)[\s,\u00a0](?=\d{3}\b)', '', context_text)
            grounded_numbers = 0
            for n in meaningful_numbers:
                n_clean = n.replace(",", "")
                variants = {n, n_clean}
                if n.endswith(".0"):
                    variants.add(n[:-2])
                if any(
                    re.search(rf'(?<!\d){re.escape(v)}(?!\d)', context_text)
                    or re.search(rf'(?<!\d){re.escape(v)}(?!\d)', ctx_norm_nums)
                    for v in variants
                ):
                    grounded_numbers += 1
            numerical_grounding = grounded_numbers / len(meaningful_numbers)
        else:
            numerical_grounding = 1.0

        score = 0.45 * citation_grounding + 0.35 * numerical_grounding + 0.20 * body_citation_score
        return round(score, 3)
