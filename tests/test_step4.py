"""
Unit та regression тести для Кроку 4: Testset, Scorers, LLM-as-a-Judge Calibration та CI Quality Gates.
"""

import json
import unittest
from pathlib import Path

from evals.scorers import CitationScorer, KeyFactsScorer, RefusalScorer, FaithfulnessScorer
from evals.judge import LLMJudge, JudgeResult
from evals.evaluator import (
    MIN_CITATION_ACCURACY,
    MIN_REFUSAL_ACCURACY,
    MIN_FAITHFULNESS,
    MIN_OVERALL_SCORE
)
from src.rag_pipeline import RAGResponse, Citation
from src.client import MockFallbackClient


class TestStep4Evals(unittest.TestCase):

    def test_testset_integrity(self):
        """Перевірка структури та повноти тестового набору (testset.json >= 20 питань)."""
        testset_path = Path("evals/testset.json")
        self.assertTrue(testset_path.exists(), "testset.json має існувати")
        
        with open(testset_path, "r", encoding="utf-8") as f:
            testset = json.load(f)

        self.assertGreaterEqual(len(testset), 20, "Тестсет повинен містити щонайменше 20 запитань")

        factual_count = sum(1 for item in testset if item.get("type") == "factual")
        unanswerable_count = sum(1 for item in testset if item.get("type") == "unanswerable")
        trap_count = sum(1 for item in testset if "trap" in item.get("type", ""))

        self.assertGreaterEqual(factual_count, 10, "Повинно бути не менше 10 фактологічних питань")
        self.assertGreaterEqual(unanswerable_count, 3, "Повинно бути не менше 3 unanswerable питань")
        self.assertGreaterEqual(trap_count, 3, "Повинно бути не менше 3 питань-пасток")

        for item in testset:
            self.assertIn("id", item)
            self.assertIn("question", item)
            self.assertIn("expected_answer", item)
            if not item.get("is_unanswerable", False):
                self.assertIn("expected_sources", item)
                self.assertIn("key_facts", item)

    def test_citation_scorer(self):
        """Перевірка детермінованого оцінювача цитувань за точним chunk_id та fallback-джерелами."""
        # 1. Точний збіг за chunk_id (основний режим)
        resp_cid = RAGResponse(
            query="test",
            answer="Answer [icao_doc9303_p3_td1_ch002]",
            citations=[Citation(doc_title="ICAO Doc 9303 Part 3", section_title="MRZ Structure", chunk_id="icao_doc9303_p3_td1_ch002")],
            cited_chunk_ids=["icao_doc9303_p3_td1_ch002"],
            retrieved_chunk_ids=["icao_doc9303_p3_td1_ch002"],
        )
        self.assertEqual(
            CitationScorer.score(resp_cid, ["ICAO Doc 9303 Part 3"], False, expected_chunk_ids=["icao_doc9303_p3_td1_ch002"]),
            1.0,
        )
        # Невірний або галюцинований chunk_id не проходить навіть якщо слова назви документа схожі!
        resp_wrong_cid = RAGResponse(
            query="test",
            answer="Answer [icao_doc9303_p3_td1_ch999]",
            citations=[Citation(doc_title="ICAO Doc 9303 Part 3", section_title="MRZ Structure", chunk_id="icao_doc9303_p3_td1_ch999")],
            cited_chunk_ids=["icao_doc9303_p3_td1_ch999"],
            retrieved_chunk_ids=["icao_doc9303_p3_td1_ch002"],
        )
        self.assertEqual(
            CitationScorer.score(resp_wrong_cid, ["ICAO Doc 9303 Part 3"], False, expected_chunk_ids=["icao_doc9303_p3_td1_ch002"]),
            0.0,
        )

        # 2. Legacy fallback (коли expected_chunk_ids не передано)
        resp_correct = RAGResponse(
            query="test",
            answer="Answer text",
            citations=[Citation(doc_title="ICAO Doc 9303 Part 3", section_title="MRZ Structure")]
        )
        score_1 = CitationScorer.score(resp_correct, ["ICAO Doc 9303 Part 3", "MRZ Structure"], False)
        self.assertEqual(score_1, 1.0)

        resp_wrong = RAGResponse(
            query="test",
            answer="Answer text",
            citations=[Citation(doc_title="Another Document", section_title="General")]
        )
        score_0 = CitationScorer.score(resp_wrong, ["ICAO Doc 9303 Part 3"], False)
        self.assertEqual(score_0, 0.0)

        # 3. Питання без відповіді (unanswerable)
        resp_unans = RAGResponse(query="test", answer="Не знаю", is_refusal=True, citations=[])
        self.assertEqual(CitationScorer.score(resp_unans, [], True), 1.0)

    def test_key_facts_scorer(self):
        """Перевірка детермінованого оцінювача наявності ключових фактів."""
        resp = RAGResponse(
            query="test",
            answer="Роздільна здатність становить 300 DPI та глибина кольору 24 біти."
        )
        # Усі факти наявні
        self.assertEqual(KeyFactsScorer.score(resp, ["300", "24 біти"], False), 1.0)
        # Частина фактів наявна
        self.assertEqual(KeyFactsScorer.score(resp, ["300", "5000 мегапікселів"], False), 0.5)
        # Для unanswerable питань
        resp_ref = RAGResponse(query="test", answer="Немає інформації", is_refusal=True)
        self.assertEqual(KeyFactsScorer.score(resp_ref, ["будь-що"], True), 1.0)

    def test_refusal_scorer(self):
        """Перевірка оцінювача коректності відмов («не знаю»)."""
        # Правильна відмова на unanswerable
        resp_ref = RAGResponse(query="test", answer="У наданих документах немає цієї інформації.", is_refusal=True)
        self.assertEqual(RefusalScorer.score(resp_ref, is_unanswerable=True), 1.0)

        # Помилка: галюцинація замість відмови на unanswerable
        resp_hallucination = RAGResponse(query="test", answer="Податок на Марсі складає 20%.", is_refusal=False)
        self.assertEqual(RefusalScorer.score(resp_hallucination, is_unanswerable=True), 0.0)

        # Фактологічне питання — не повинно бути відмови
        self.assertEqual(RefusalScorer.score(resp_hallucination, is_unanswerable=False), 1.0)
        self.assertEqual(RefusalScorer.score(resp_ref, is_unanswerable=False), 0.0)

    def test_faithfulness_scorer(self):
        """Перевірка оцінювача Faithfulness (відсутність галюцинацій та заземлення)."""
        # 1. Відмова без відповіді -> 100% faithful
        resp_ref = RAGResponse(query="test", answer="Не знаю", is_refusal=True)
        self.assertEqual(FaithfulnessScorer.score(resp_ref, "Будь-який контекст"), 1.0)

        # 2. Обґрунтована відповідь з точним chunk_id та числами з контексту
        context = "[ДЖЕРЕЛО 1 | CHUNK_ID: icao_doc9303_p3_td1_ch001]:\nchunk_id: icao_doc9303_p3_td1_ch001\nДокумент: ICAO Doc 9303 Part 3\nЗміст:\nРоздільна здатність має бути 300 DPI."
        resp_grounded = RAGResponse(
            query="test",
            answer="Мінімальна роздільна здатність 300 DPI [icao_doc9303_p3_td1_ch001].",
            citations=[Citation(doc_title="ICAO Doc 9303 Part 3", section_title="Scope", chunk_id="icao_doc9303_p3_td1_ch001")],
            retrieved_chunk_ids=["icao_doc9303_p3_td1_ch001"],
        )
        score = FaithfulnessScorer.score(resp_grounded, context)
        self.assertGreaterEqual(score, 0.9, "Faithfulness для заземленої за chunk_id відповіді має бути >= 0.9")

        # 3. Галюцинований chunk_id (відсутній у контексті) має знижувати faithfulness, навіть якщо назва документа має спільні слова
        resp_bad_cid = RAGResponse(
            query="test",
            answer="Мінімальна роздільна здатність 300 DPI [icao_doc9303_p3_td1_ch999].",
            citations=[Citation(doc_title="ICAO Doc 9303 Part 3", section_title="Scope", chunk_id="icao_doc9303_p3_td1_ch999")],
            retrieved_chunk_ids=["icao_doc9303_p3_td1_ch001"],
        )
        self.assertLess(FaithfulnessScorer.score(resp_bad_cid, context), 0.6)

        # 4. Порожня відповідь
        resp_empty = RAGResponse(query="test", answer="")
        self.assertEqual(FaithfulnessScorer.score(resp_empty, context), 0.0)

        # 5. Перевірка, що число "7" не збігається з "2017" у контексті (захист від false positive)
        ctx_2017 = "chunk_id: icao_doc9303_ch000\nДокумент ICAO Doc 9303 прийнято у 2017 році."
        resp_hallucinated_num = RAGResponse(
            query="test",
            answer="Ваговий коефіцієнт становить 7 [icao_doc9303_ch000].",
            citations=[Citation(doc_title="ICAO Doc 9303", section_title="Section 1", chunk_id="icao_doc9303_ch000")],
            retrieved_chunk_ids=["icao_doc9303_ch000"],
        )
        score_hallucinated = FaithfulnessScorer.score(resp_hallucinated_num, ctx_2017)
        self.assertLess(score_hallucinated, 1.0, "Число 7 не повинно зараховуватись як заземлене через '2017'")

    def test_judge_calibration_file_and_metrics(self):
        """Перевірка Dev та незалежної Holdout вибірок для калібрування LLM-as-a-Judge (відсутність перетину та A/B v1 -> v2)."""
        calib_path = Path("evals/calibration_sample.json")
        holdout_path = Path("evals/calibration_holdout.json")
        self.assertTrue(calib_path.exists(), "calibration_sample.json (Dev) має існувати")
        self.assertTrue(holdout_path.exists(), "calibration_holdout.json (Unseen Holdout) має існувати")

        with open(calib_path, "r", encoding="utf-8") as f:
            dev_samples = json.load(f)
        with open(holdout_path, "r", encoding="utf-8") as f:
            holdout_samples = json.load(f)

        self.assertGreaterEqual(len(dev_samples), 15, "Dev-вибірка має містити >= 15 реальних відповідей")
        self.assertGreaterEqual(len(holdout_samples), 12, "Unseen Holdout-вибірка має містити >= 12 реальних відповідей")

        dev_questions = {s["question"].strip().lower() for s in dev_samples}
        holdout_questions = {s["question"].strip().lower() for s in holdout_samples}
        self.assertEqual(
            len(dev_questions & holdout_questions),
            0,
            "Holdout-вибірка НЕ повинна перетинатися за запитаннями з Dev-вибіркою, на якій калібрували суддю!",
        )

        for s in dev_samples + holdout_samples:
            self.assertIn("id", s)
            self.assertIn("question", s)
            self.assertIn("ground_truth", s)
            self.assertIn("candidate_answer", s)
            self.assertIn("human_correctness_score", s)
            self.assertTrue(s.get("is_real_system_output"), "Кожен зразок має бути реальною відповіддю системи")
            self.assertTrue(0.0 <= s["human_correctness_score"] <= 1.0)

        # Перевірка A/B калібрування судді на відкладеному Holdout-спліті в офлайн-режимі
        mock_judge = LLMJudge(llm_client=MockFallbackClient(model_name="mock-judge"))
        calib_report = mock_judge.run_calibration(calib_path, holdout_file=holdout_path, compare_before_after=True)
        self.assertEqual(calib_report["primary_evaluation_split"], "holdout_unseen")
        self.assertIn("dev_split", calib_report)
        self.assertIn("holdout_split", calib_report)
        self.assertGreater(
            calib_report["agreement_rate_percent"],
            calib_report["before_calibration_v1"]["agreement_rate_percent"],
        )

    def test_quality_gate_thresholds(self):
        """Перевірка наявності коректних числових порогів для CI."""
        self.assertEqual(MIN_CITATION_ACCURACY, 80.0)
        self.assertEqual(MIN_REFUSAL_ACCURACY, 90.0)
        self.assertEqual(MIN_FAITHFULNESS, 80.0)
        self.assertEqual(MIN_OVERALL_SCORE, 80.0)


if __name__ == "__main__":
    unittest.main()
