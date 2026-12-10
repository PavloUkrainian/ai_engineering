"""
Ініціалізація локальної бази даних реєстру KYC та санкційного скринінгу (SQLite).
База містить виключно синтетичні тестові записи (No PII) з розподілом за групами доступу (RBAC)
для перевірки роботи MCP-сервера в режимі найменших привілеїв (Read-Only + Whitelist + 403).
"""

import sqlite3
from pathlib import Path
from typing import Optional

DEFAULT_KYC_DB_PATH = Path("data/kyc_registry.db")

SEED_KYC_CASES = [
    (
        "KYC-2026-001",
        "SUBJ-101",
        "tier1_kyc",
        "ID_CARD",
        320,
        142.5,
        0.98,
        "primary_onboarding",
        "VERIFIED",
        "low",
        "ID-картка TD1 пройшла перевірку контрольних сум MRZ, OVI та відеоверифікацію згідно з Положенням НБУ №65.",
        "2026-11-10T09:15:00Z",
    ),
    (
        "KYC-2026-002",
        "SUBJ-102",
        "tier1_kyc",
        "DRIVERS_LICENSE",
        180,
        64.0,
        0.96,
        "citizenship_and_bank_account",
        "PENDING_REVIEW",
        "high",
        "Завантажено скан водійського посвідчення з роздільною здатністю 180 DPI та розмиттям (Laplacian 64.0) для підтвердження громадянства України та відкриття рахунку.",
        "2026-11-12T11:40:00Z",
    ),
    (
        "KYC-2026-003",
        "SUBJ-103",
        "tier1_kyc",
        "FOREIGN_PASSPORT",
        600,
        210.0,
        0.89,
        "crypto_edd_onboarding",
        "ESCALATED",
        "high",
        "Закордонний паспорт TD3 (600 DPI). Під час відеоверифікації схожість обличчя склала 0.89, очікуваний оборот з віртуальними активами — 45 000 грн/міс.",
        "2026-11-14T14:20:00Z",
    ),
    (
        "KYC-2026-004",
        "SUBJ-204",
        "tier1_kyc",
        "ID_CARD",
        350,
        160.0,
        0.97,
        "primary_onboarding",
        "HOLD_AML",
        "critical",
        "Документ якісний (350 DPI), але онбординг призупинено для обов'язкового AML/PEP скринінгу суб'єкта SUBJ-204.",
        "2026-11-15T16:05:00Z",
    ),
    (
        "KYC-2026-403",
        "SUBJ-999",
        "aml_restricted_pep",
        "FOREIGN_PASSPORT",
        600,
        195.0,
        0.99,
        "special_fiu_investigation",
        "LOCKED_FIU",
        "critical",
        "ЗАКРИТЕ РОЗСЛІДУВАННЯ ДЕРЖФІНМОНІТОРИНГУ: підозра на санкційний обхід іноземного PEP. Доступ дозволено виключно групі aml_restricted_pep.",
        "2026-11-16T08:00:00Z",
    ),
    (
        "KYC-2026-500",
        "SUBJ-888",
        "vip_private_banking",
        "FOREIGN_PASSPORT",
        600,
        220.0,
        0.99,
        "private_wealth_management",
        "VERIFIED_VIP",
        "medium",
        "Клієнт Private Banking — картка доступна лише персональним комплаєнс-офіцерам групи vip_private_banking.",
        "2026-11-16T10:30:00Z",
    ),
]

SEED_SANCTIONS_WATCHLIST = [
    (
        "SUBJ-101",
        "tier1_kyc",
        "CLEAR",
        "NONE",
        "NONE",
        12,
        "2026-11-10T09:14:00Z",
        "Збігів у санкційних списках РНБО, ЄС, OFAC та реєстрі PEP не виявлено.",
    ),
    (
        "SUBJ-102",
        "tier1_kyc",
        "CLEAR",
        "NONE",
        "NONE",
        28,
        "2026-11-12T11:39:00Z",
        "Санкційних збігів немає; підвищений операційний ризик пов'язаний лише з якістю документа.",
    ),
    (
        "SUBJ-103",
        "tier1_kyc",
        "CLEAR",
        "NONE",
        "NONE",
        45,
        "2026-11-14T14:18:00Z",
        "Санкційних збігів немає; застосовується моніторинг операцій з віртуальними активами.",
    ),
    (
        "SUBJ-204",
        "tier1_kyc",
        "MATCH_PEP",
        "NATIONAL_PEP",
        "NONE",
        85,
        "2026-11-15T16:00:00Z",
        "Виявлено активний статус національного публічного діяча (NATIONAL_PEP за FATF Rec. 12): потрібне погодження керівництва та підтвердження джерел статків.",
    ),
    (
        "SUBJ-999",
        "aml_restricted_pep",
        "SANCTIONED_CONFIDENTIAL",
        "FOREIGN_PEP",
        "RNBO_UA,OFAC_SDN",
        99,
        "2026-11-16T07:55:00Z",
        "Конфіденційний запис фінансової розвідки (група aml_restricted_pep).",
    ),
]


def ensure_kyc_database(db_path: Optional[Path] = None, force_reset: bool = False) -> Path:
    """
    Створює та наповнює локальну базу даних реєстру KYC, якщо вона ще не існує.
    Ця функція викликається на етапі ініціалізації інфраструктури до запуску read-only MCP-сервера.
    """
    target_path = Path(db_path or DEFAULT_KYC_DB_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if force_reset and target_path.exists():
        target_path.unlink()

    conn = sqlite3.connect(str(target_path))
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS kyc_cases (
                case_id TEXT PRIMARY KEY,
                applicant_code TEXT NOT NULL,
                access_group TEXT NOT NULL,
                document_type TEXT NOT NULL,
                scan_dpi INTEGER NOT NULL,
                blur_laplacian REAL NOT NULL,
                liveness_score REAL NOT NULL,
                verification_purpose TEXT NOT NULL,
                status TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                notes TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sanctions_watchlist (
                subject_code TEXT PRIMARY KEY,
                access_group TEXT NOT NULL,
                match_status TEXT NOT NULL,
                pep_category TEXT NOT NULL,
                sanctions_lists TEXT NOT NULL,
                risk_score INTEGER NOT NULL,
                last_screened_at TEXT NOT NULL,
                summary TEXT NOT NULL
            )
            """
        )

        cur.executemany(
            """
            INSERT OR REPLACE INTO kyc_cases (
                case_id, applicant_code, access_group, document_type,
                scan_dpi, blur_laplacian, liveness_score, verification_purpose,
                status, risk_level, notes, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            SEED_KYC_CASES,
        )
        cur.executemany(
            """
            INSERT OR REPLACE INTO sanctions_watchlist (
                subject_code, access_group, match_status, pep_category,
                sanctions_lists, risk_score, last_screened_at, summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            SEED_SANCTIONS_WATCHLIST,
        )
        conn.commit()
    finally:
        conn.close()

    return target_path
