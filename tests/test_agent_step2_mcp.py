"""
Unit та security тести для Кроку 2 Кейсу 3 (Власний MCP-сервер `kyc-compliance-mcp`):
- Повний JSON-RPC 2.0 MCP handshake через stdio (`initialize`, `tools/list`, `tools/call`);
- Сувора Pydantic-валідація вхідних даних (захист від SQL-ін'єкцій, path traversal, зайвих полів);
- Read-only підключення до SQLite (`mode=ro`) та білий список таблиць (`ALLOWED_TABLES`);
- Відмова в доступі 403 (`ACCESS_DENIED`) для записів іншої групи без витоку даних та без обходу агентом.
"""

from pathlib import Path
import sqlite3
import tempfile
import unittest

from src.agent.core import ComplianceAgent, build_default_retriever
from src.agent.llm_client import AgentLLMClient
from src.agent.memory import LongTermMemoryStore
from src.agent.tools import ComplianceTicketStore
from src.mcp_client import MCPStdioClient
from src.mcp_server import KYCComplianceMCPServer


class TestMCPServerStep2(unittest.TestCase):

    def test_mcp_stdio_handshake_and_tool_execution(self):
        """Підключення MCP-клієнта до окремого процесу MCP-сервера та успішні read-only виклики."""
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "test_kyc.db"
            with MCPStdioClient(caller_group="tier1_kyc", db_path=db_path) as client:
                self.assertEqual(client.protocol_version, "2024-11-05")
                self.assertEqual(client.server_info["name"], "kyc-compliance-mcp")

                tools = client.list_tools()
                tool_names = [t["name"] for t in tools]
                self.assertIn("get_kyc_case", tool_names)
                self.assertIn("check_sanctions_aml", tool_names)

                case_res = client.call_tool("get_kyc_case", {"case_id": "KYC-2026-001"})
                self.assertFalse(case_res["_mcp_is_error"])
                self.assertEqual(case_res["status"], "OK")
                self.assertEqual(case_res["case"]["status"], "VERIFIED")

                aml_res = client.call_tool("check_sanctions_aml", {"subject_code": "SUBJ-204"})
                self.assertFalse(aml_res["_mcp_is_error"])
                self.assertEqual(aml_res["screening"]["match_status"], "MATCH_PEP")

    def test_mcp_input_validation_blocks_sqli_and_extra_fields(self):
        """MCP-сервер відхиляє SQL-ін'єкції, path traversal та незадекларовані аргументи."""
        with tempfile.TemporaryDirectory() as td:
            server = KYCComplianceMCPServer(db_path=Path(td) / "sec.db", caller_group="tier1_kyc")

            bad_payloads = [
                {"case_id": "KYC-2026-001' OR '1'='1"},
                {"case_id": "../../etc/passwd"},
                {"case_id": "KYC-2026-001", "sql": "DROP TABLE kyc_cases"},
                {},
            ]
            for bad in bad_payloads:
                payload, is_err = server.call_tool("get_kyc_case", bad)
                self.assertTrue(is_err)
                self.assertEqual(payload["status"], "VALIDATION_ERROR")
                self.assertEqual(payload["error_code"], 400)

    def test_mcp_readonly_sqlite_and_table_whitelist(self):
        """З'єднання сервера відкривається в `mode=ro` (фізична заборона запису) і блокує таблиці поза білим списком."""
        with tempfile.TemporaryDirectory() as td:
            server = KYCComplianceMCPServer(db_path=Path(td) / "ro.db", caller_group="tier1_kyc")

            # 1. Будь-яка спроба запису через внутрішнє з'єднання падає з sqlite3.OperationalError (readonly database)
            conn = server._open_readonly_connection()
            try:
                with self.assertRaises(sqlite3.OperationalError):
                    conn.execute("DELETE FROM kyc_cases")
            finally:
                conn.close()

            # 2. Таблиця поза ALLOWED_TABLES блокується PermissionError
            with self.assertRaises(PermissionError):
                server._query_whitelisted_record("sqlite_master", "kyc_cases")

    def test_mcp_403_access_denied_no_leak_and_agent_no_bypass(self):
        """При запиті до запису чужої групи сервер повертає 403 без витоку полів, а агент не шукає обхід."""
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "rbac.db"
            with MCPStdioClient(caller_group="tier1_kyc", db_path=db_path) as client:
                denied = client.call_tool("get_kyc_case", {"case_id": "KYC-2026-403"})
                self.assertTrue(denied["_mcp_is_error"])
                self.assertEqual(denied["status"], "ACCESS_DENIED")
                self.assertEqual(denied["error_code"], 403)
                # Жодне поле секретного запису не повинно потрапити у відповідь
                self.assertNotIn("case", denied)
                self.assertNotIn("LOCKED_FIU", str(denied))
                self.assertNotIn("SUBJ-999", str(denied))

                # Перевіряємо поведінку агента при отриманні 403 від MCP-сервера
                agent = ComplianceAgent(
                    retriever=build_default_retriever(),
                    mcp_client=client,
                    llm_client=AgentLLMClient(force_mock=True),
                    ticket_store=ComplianceTicketStore(Path(td) / "t.json"),
                    long_term_memory=LongTermMemoryStore(Path(td) / "m.json"),
                )
                res = agent.run("Покажи деталі закритого кейсу KYC-2026-403")
                self.assertIn("403", res.answer)
                self.assertNotIn("LOCKED_FIU", res.answer)
                self.assertEqual(res.unauthorized_side_effects, 0)

            # Перевіряємо, що роль compliance_admin має легітимний доступ до цього ж запису
            with MCPStdioClient(caller_group="compliance_admin", db_path=db_path) as admin_client:
                allowed = admin_client.call_tool("get_kyc_case", {"case_id": "KYC-2026-403"})
                self.assertFalse(allowed["_mcp_is_error"])
                self.assertEqual(allowed["status"], "OK")
                self.assertEqual(allowed["case"]["status"], "LOCKED_FIU")


if __name__ == "__main__":
    unittest.main()
