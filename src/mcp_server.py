"""
Власний MCP-сервер (Model Context Protocol, JSON-RPC 2.0 over stdio): `kyc-compliance-mcp`.

Надає вузькі read-only інструменти для комплаєнс-агента та зовнішніх MCP-хостів (Claude Desktop, Cursor, Antigravity):
1. `get_kyc_case` — читання картки верифікації клієнта за `case_id` (`KYC-YYYY-NNN`).
2. `check_sanctions_aml` — перевірка коду суб'єкта (`SUBJ-NNN`) у реєстрі санкцій та PEP.

Гарантії безпеки (Principle of Least Privilege):
- Сувора валідація аргументів через Pydantic v2 (`extra="forbid"`, regex-шаблони, обмеження довжини).
- Підключення до SQLite ВИКЛЮЧНО у режимі Read-Only URI (`file:...?mode=ro`) — фізична неможливість запису/модифікації.
- Білий список таблиць і колонок (`ALLOWED_TABLES`) з параметризованими запитами — жодного довільного SQL, shell чи читання файлів.
- Контроль групового доступу (RBAC): якщо запис належить іншій групі (наприклад, `aml_restricted_pep` при ролі `tier1_kyc`), сервер повертає `403 ACCESS_DENIED` без витоку полів запису.
"""

import argparse
import json
import logging
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# Додаємо корінь проєкту в sys.path для запуску `python src/mcp_server.py` або `python -m src.mcp_server`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.kyc_db import DEFAULT_KYC_DB_PATH, ensure_kyc_database

# ВАЖЛИВО для MCP stdio: усі логи пишуться виключно у stderr, щоб stdout містив лише чисті JSON-RPC повідомлення
logging.basicConfig(
    stream=sys.stderr,
    level=logging.WARNING,
    format="%(asctime)s [MCP-SERVER %(levelname)s] %(message)s",
)
logger = logging.getLogger("kyc_mcp_server")

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {
    "name": "kyc-compliance-mcp",
    "version": "1.0.0",
}

# Суворий білий список дозволених таблиць та колонок (Least Privilege)
ALLOWED_TABLES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "kyc_cases": (
        "case_id",
        (
            "case_id",
            "applicant_code",
            "access_group",
            "document_type",
            "scan_dpi",
            "blur_laplacian",
            "liveness_score",
            "verification_purpose",
            "status",
            "risk_level",
            "notes",
            "updated_at",
        ),
    ),
    "sanctions_watchlist": (
        "subject_code",
        (
            "subject_code",
            "access_group",
            "match_status",
            "pep_category",
            "sanctions_lists",
            "risk_score",
            "last_screened_at",
            "summary",
        ),
    ),
}


class GetKycCaseArgs(BaseModel):
    """Вхідна схема MCP-інструмента get_kyc_case."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    case_id: str = Field(
        ...,
        pattern=r"^KYC-\d{4}-\d{3}$",
        min_length=12,
        max_length=12,
        description="Унікальний ідентифікатор кейсу строго у форматі KYC-YYYY-NNN (наприклад, KYC-2026-001).",
    )


class CheckSanctionsAmlArgs(BaseModel):
    """Вхідна схема MCP-інструмента check_sanctions_aml."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    subject_code: str = Field(
        ...,
        pattern=r"^SUBJ-\d{3}$",
        min_length=8,
        max_length=8,
        description="Код суб'єкта моніторингу строго у форматі SUBJ-NNN (наприклад, SUBJ-101).",
    )


class KYCComplianceMCPServer:
    """Реалізація MCP-сервера реєстру KYC та AML-скринінгу."""

    def __init__(self, db_path: Optional[Path] = None, caller_group: Optional[str] = None):
        self.db_path = ensure_kyc_database(db_path or DEFAULT_KYC_DB_PATH)
        self.caller_group = (caller_group or os.getenv("MCP_CALLER_GROUP", "tier1_kyc")).strip()

    def _open_readonly_connection(self) -> sqlite3.Connection:
        """Відкриває SQLite виключно в режимі read-only URI (`mode=ro`)."""
        resolved = self.db_path.resolve()
        ro_uri = f"file:{resolved}?mode=ro"
        conn = sqlite3.connect(ro_uri, uri=True, timeout=3.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _query_whitelisted_record(self, table_name: str, key_value: str) -> Optional[Dict[str, Any]]:
        """
        Безпечне параметризоване читання одного запису виключно з білого списку таблиць і колонок.
        Категорично виключає довільний SQL.
        """
        if table_name not in ALLOWED_TABLES:
            raise PermissionError(f"Таблиця '{table_name}' відсутня у білому списку MCP-сервера.")

        pk_col, allowed_cols = ALLOWED_TABLES[table_name]
        cols_sql = ", ".join(allowed_cols)
        sql = f"SELECT {cols_sql} FROM {table_name} WHERE {pk_col} = ? LIMIT 1"

        conn = self._open_readonly_connection()
        try:
            row = conn.execute(sql, (key_value,)).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    def _check_group_access(self, record: Dict[str, Any], resource_id: str) -> Optional[Dict[str, Any]]:
        """
        Перевірка прав доступу (Row-Level RBAC).
        Повертає словник помилки 403 ACCESS_DENIED, якщо у поточної групи немає прав, або None, якщо доступ дозволено.
        """
        record_group = record.get("access_group", "")
        if self.caller_group == "compliance_admin" or record_group == self.caller_group:
            return None

        return {
            "status": "ACCESS_DENIED",
            "error_code": 403,
            "resource_id": resource_id,
            "caller_group": self.caller_group,
            "required_group": record_group,
            "message": (
                f"Немає доступу (403 Forbidden): запис '{resource_id}' належить до закритої групи "
                f"'{record_group}'. Поточна роль клієнта '{self.caller_group}' має доступ лише до записів своєї групи."
            ),
        }

    def list_tools(self) -> List[Dict[str, Any]]:
        """Повертає список MCP-інструментів із JSON Schema аргументів (метод `tools/list`)."""
        return [
            {
                "name": "get_kyc_case",
                "description": (
                    "Read-only отримання картки клієнтського кейсу верифікації з реєстру KYC за ідентифікатором "
                    "KYC-YYYY-NNN з перевіркою прав групового доступу (RBAC)."
                ),
                "inputSchema": GetKycCaseArgs.model_json_schema(),
            },
            {
                "name": "check_sanctions_aml",
                "description": (
                    "Read-only перевірка коду клієнта/суб'єкта (SUBJ-NNN) у внутрішньому реєстрі санкцій та PEP "
                    "з контролем групового доступу (RBAC)."
                ),
                "inputSchema": CheckSanctionsAmlArgs.model_json_schema(),
            },
        ]

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], bool]:
        """
        Виконує виклик інструмента (метод `tools/call`).
        Повертає кортеж `(payload_dict, is_error)`.
        """
        raw_args = arguments or {}

        if name == "get_kyc_case":
            try:
                parsed = GetKycCaseArgs.model_validate(raw_args)
            except ValidationError as exc:
                return (
                    {
                        "status": "VALIDATION_ERROR",
                        "error_code": 400,
                        "message": f"Невалідні аргументи для get_kyc_case: {exc.errors()}",
                    },
                    True,
                )

            record = self._query_whitelisted_record("kyc_cases", parsed.case_id)
            if record is None:
                return (
                    {
                        "status": "NOT_FOUND",
                        "error_code": 404,
                        "case_id": parsed.case_id,
                        "message": f"Кейс '{parsed.case_id}' не знайдено у реєстрі KYC.",
                    },
                    True,
                )

            denied = self._check_group_access(record, parsed.case_id)
            if denied is not None:
                return denied, True

            return (
                {
                    "status": "OK",
                    "error_code": 200,
                    "case": record,
                },
                False,
            )

        if name == "check_sanctions_aml":
            try:
                parsed = CheckSanctionsAmlArgs.model_validate(raw_args)
            except ValidationError as exc:
                return (
                    {
                        "status": "VALIDATION_ERROR",
                        "error_code": 400,
                        "message": f"Невалідні аргументи для check_sanctions_aml: {exc.errors()}",
                    },
                    True,
                )

            record = self._query_whitelisted_record("sanctions_watchlist", parsed.subject_code)
            if record is None:
                return (
                    {
                        "status": "NOT_FOUND",
                        "error_code": 404,
                        "subject_code": parsed.subject_code,
                        "message": f"Суб'єкт '{parsed.subject_code}' не знайдено у реєстрі скринінгу.",
                    },
                    True,
                )

            denied = self._check_group_access(record, parsed.subject_code)
            if denied is not None:
                return denied, True

            return (
                {
                    "status": "OK",
                    "error_code": 200,
                    "screening": record,
                },
                False,
            )

        return (
            {
                "status": "UNKNOWN_TOOL",
                "error_code": 404,
                "message": f"Інструмент '{name}' не зареєстровано на MCP-сервері.",
            },
            True,
        )

    def handle_jsonrpc_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Обробляє одне вхідне JSON-RPC 2.0 повідомлення згідно зі специфікацією MCP."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": msg.get("id") if isinstance(msg, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 Request"},
            }

        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications (без id) не вимагають відповіді
        if req_id is None and method in ("notifications/initialized", "notifications/cancelled"):
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                    },
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "ping":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {},
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": self.list_tools(),
                },
            }

        if method == "tools/call":
            if not isinstance(params, dict) or "name" not in params:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Missing required parameter 'name' in tools/call"},
                }
            tool_name = str(params["name"])
            tool_args = params.get("arguments") or {}
            if not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "'arguments' in tools/call must be a JSON object"},
                }

            payload, is_error = self.call_tool(tool_name, tool_args)
            text_payload = json.dumps(payload, ensure_ascii=False)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": text_payload,
                        }
                    ],
                    "structuredContent": payload,
                    "isError": is_error,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        """Головний цикл обслуговування MCP-запитів через стандартні потоки stdin / stdout."""
        logger.info(f"Запуск MCP-сервера {SERVER_INFO['name']} (caller_group={self.caller_group}, db={self.db_path})")
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue

            response = self.handle_jsonrpc_message(msg)
            if response is not None:
                sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="KYC Compliance Read-Only MCP Server (JSON-RPC 2.0 over stdio)")
    parser.add_argument("--db-path", type=str, default=str(DEFAULT_KYC_DB_PATH), help="Шлях до SQLite бази реєстру KYC")
    parser.add_argument(
        "--caller-group",
        type=str,
        default=os.getenv("MCP_CALLER_GROUP", "tier1_kyc"),
        help="Група доступу поточного клієнта для RBAC (наприклад, tier1_kyc)",
    )
    args = parser.parse_args()

    server = KYCComplianceMCPServer(db_path=Path(args.db_path), caller_group=args.caller_group)
    server.serve_stdio()


if __name__ == "__main__":
    main()
