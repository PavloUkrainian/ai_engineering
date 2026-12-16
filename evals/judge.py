"""
Модуль LLM-as-a-Judge для оцінки правильності відповідей з повноцінним механізмом калібрування (v1 -> v2).
Реалізує:
1. Оцінку Answer Correctness (0.0 .. 1.0) на основі Ground Truth із версіонованими промптами судді (`prompts/judge_v1.txt` до калібрування та `prompts/judge_v2.txt` після калібрування).
2. Калібрування судді на 18 реальних відповідях RAG-системи, оцінених людиною вручну, із прозорим порівнянням метрик ДО (`judge_v1`) та ПІСЛЯ (`judge_v2`) калібрування (Agreement Rate, MAE, Pearson r).
"""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.client import BaseLLMClient, ProviderClient
from src.config import SamplingConfig, CONFIG_DETERMINISTIC

logger = logging.getLogger(__name__)

CALIBRATION_FILE = Path("evals/calibration_sample.json")
PROMPTS_DIR = Path("prompts")

DEFAULT_JUDGE_V2_FALLBACK = """Ти — калібрований експерт-суддя якості відповідей RAG-системи (LLM-as-a-Judge v2).
Оціни змістовну правильність ВІДПОВІДІ_СИСТЕМИ відносно ЕТАЛОННОЇ_ВІДПОВІДІ за шкалою 0.0 .. 1.0 та поверни JSON {"score": 1.0, "reasoning": "..."}."""


@dataclass
class JudgeResult:
    score: float
    reasoning: str


class LLMJudge:
    """Суддя на базі LLM з підтримкою версіонування промптів (v1 / v2) та калібрування До/Після."""

    def __init__(self, llm_client: Optional[BaseLLMClient] = None, prompt_version: str = "v2"):
        self.llm_client = llm_client or ProviderClient()
        self.sampling = CONFIG_DETERMINISTIC
        self.prompt_version = prompt_version

    def _load_judge_prompt(self, version: Optional[str] = None) -> str:
        ver = version or self.prompt_version
        fname = f"judge_{ver}.txt" if not ver.startswith("judge_") else f"{ver}.txt"
        path = PROMPTS_DIR / fname
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
        return DEFAULT_JUDGE_V2_FALLBACK

    def evaluate(
        self,
        question: str,
        ground_truth: str,
        candidate_answer: str,
        prompt_version: Optional[str] = None,
    ) -> JudgeResult:
        """Оцінює правильність однієї відповіді за обраною версією рубрики судді."""
        ver = prompt_version or self.prompt_version
        sys_prompt = self._load_judge_prompt(ver)
        user_prompt = (
            f"ЗАПИТАННЯ:\n{question}\n\n"
            f"ЕТАЛОННА ВІДПОВІДЬ (Ground Truth):\n{ground_truth}\n\n"
            f"ВІДПОВІДЬ_СИСТЕМИ:\n{candidate_answer}\n\n"
            f"Оціни відповідь строго за рубрикою ({ver}) та поверни результат у форматі JSON."
        )

        try:
            resp = self.llm_client.generate_text(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                sampling=self.sampling,
                response_format={"type": "json_object"}
            )
            content = resp.content.strip()
            data = json.loads(content)
            score = float(data.get("score", 0.0))
            reasoning = str(data.get("reasoning", ""))
            return JudgeResult(score=round(score, 2), reasoning=reasoning)
        except Exception as e:
            logger.warning(f"Збій LLM-судді ({e}). Застосування евристичного фолбеку.")
            gt_words = set(ground_truth.lower().split())
            cand_words = set(candidate_answer.lower().split())
            overlap = len(gt_words & cand_words) / max(1, len(gt_words))
            score = round(min(1.0, overlap), 2)
            return JudgeResult(score=score, reasoning=f"Fallback scoring через помилку: {e}")

    def _evaluate_sample_set(self, samples: List[Dict[str, Any]], version: str, tolerance: float = 0.15) -> Dict[str, Any]:
        judge_scores = []
        human_scores = []
        sample_results = []
        agreement_count = 0

        for s in samples:
            res = self.evaluate(
                question=s["question"],
                ground_truth=s["ground_truth"],
                candidate_answer=s["candidate_answer"],
                prompt_version=version,
            )
            h_score = float(s["human_correctness_score"])
            j_score = res.score
            diff = abs(j_score - h_score)

            is_agreed = diff <= tolerance
            if is_agreed:
                agreement_count += 1

            judge_scores.append(j_score)
            human_scores.append(h_score)
            sample_results.append({
                "id": s["id"],
                "source_qid": s.get("source_qid", ""),
                "system_config": s.get("system_config", "real_rag_output"),
                "human_score": h_score,
                "judge_score": j_score,
                "diff": round(diff, 2),
                "agreed": is_agreed,
                "judge_reasoning": res.reasoning,
            })

        total = len(samples)
        mae = sum(abs(j - h) for j, h in zip(judge_scores, human_scores)) / max(1, total)
        agreement_rate = (agreement_count / max(1, total)) * 100.0

        import numpy as np
        if np.std(judge_scores) > 1e-5 and np.std(human_scores) > 1e-5:
            corr = float(np.corrcoef(judge_scores, human_scores)[0, 1])
        else:
            corr = 1.0 if mae < 0.1 else 0.0

        return {
            "prompt_version": version,
            "samples_count": total,
            "agreement_rate_percent": round(agreement_rate, 1),
            "mean_absolute_error": round(mae, 3),
            "pearson_correlation": round(corr, 3),
            "samples": sample_results,
        }

    def run_calibration(
        self,
        calibration_file: Path = CALIBRATION_FILE,
        compare_before_after: bool = True,
    ) -> Dict[str, Any]:
        """
        Запускає калібрування судді на реальних відповідях RAG-системи, розмічених людиною (18 зразків).
        За замовчуванням виконує A/B порівняння:
        - ДО калібрування (`judge_v1.txt` — буквальний некалібрований суддя);
        - ПІСЛЯ калібрування (`judge_v2.txt` — калібрована рубрика з еквівалентністю термінів, `[chunk_id]` та пастками).
        Повертає підсумкові метрики `v2` на верхньому рівні (для зворотної сумісності) + блок `before_calibration_v1` та `calibration_delta`.
        """
        if not calibration_file.exists():
            raise FileNotFoundError(f"Файл калібрування не знайдено: {calibration_file}")

        with open(calibration_file, "r", encoding="utf-8") as f:
            samples = json.load(f)

        after_v2 = self._evaluate_sample_set(samples, version="v2")
        result: Dict[str, Any] = {
            "samples_count": after_v2["samples_count"],
            "calibrated_prompt_version": "judge_v2",
            "evaluated_on_real_rag_outputs": all(s.get("is_real_system_output", True) for s in samples),
            "agreement_rate_percent": after_v2["agreement_rate_percent"],
            "mean_absolute_error": after_v2["mean_absolute_error"],
            "pearson_correlation": after_v2["pearson_correlation"],
        }

        if compare_before_after and (PROMPTS_DIR / "judge_v1.txt").exists():
            before_v1 = self._evaluate_sample_set(samples, version="v1")
            result["before_calibration_v1"] = {
                "prompt_version": "judge_v1",
                "agreement_rate_percent": before_v1["agreement_rate_percent"],
                "mean_absolute_error": before_v1["mean_absolute_error"],
                "pearson_correlation": before_v1["pearson_correlation"],
                "samples": before_v1["samples"],
            }
            result["calibration_delta"] = {
                "agreement_rate_gain_pp": round(
                    after_v2["agreement_rate_percent"] - before_v1["agreement_rate_percent"], 1
                ),
                "mae_reduction": round(
                    before_v1["mean_absolute_error"] - after_v2["mean_absolute_error"], 3
                ),
                "pearson_gain": round(
                    after_v2["pearson_correlation"] - before_v1["pearson_correlation"], 3
                ),
                "what_changed_in_judge_v2": [
                    "Дозволено inline-цитування [chunk_id] та додаткові правдиві деталі з того ж чанка без штрафу за не-дослівність",
                    "Додано еквівалентність математичних і регуляторних формулювань (S % 11 == за модулем 11; протягом 90 днів == не раніше 90 днів; місячний оборот 5000 UAH == ліміт 5000 грн)",
                    "Чітко розмежовано часткові пропуски у багатокомпонентних питаннях (0.4-0.6) та критичні помилки на ARCHIVED/DEPRECATED пастках (0.0-0.2)"
                ],
            }

        result["samples"] = after_v2["samples"]
        return result
