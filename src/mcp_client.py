"""
MCP-клієнт (Model Context Protocol, JSON-RPC 2.0 over stdio) для підключення агента до `src/mcp_server.py`.

Запускає MCP-сервер як окремий дочірній процес ОС, виконує офіційний MCP handshake
(`initialize` -> `notifications/initialized`), виявляє інструменти через `tools/list`
та викликає їх через `tools/call` з контролем таймаутів.
"""

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional


class MCPClientError(RuntimeError):
    """Базова помилка протоколу або транспорту MCP-клієнта."""


class MCPToolTimeoutError(TimeoutError):
    """Перевищення таймауту очікування відповіді від MCP-сервера."""


class MCPStdioClient:
    """Клієнт підключення до локального MCP-сервера через stdio транспорт."""

    def __init__(
        self,
        caller_group: str = "tier1_kyc",
        db_path: Optional[Path] = None,
        startup_timeout: float = 5.0,
    ):
        self.caller_group = caller_group
        self.db_path = Path(db_path) if db_path else None
        self.startup_timeout = startup_timeout

        self._proc: Optional[subprocess.Popen] = None
        self._stdout_queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._next_id = 1
        self.server_info: Dict[str, Any] = {}
        self.protocol_version: str = ""

    def connect(self) -> Dict[str, Any]:
        """Запускає MCP-сервер у підпроцесі та виконує `initialize` handshake."""
        if self._proc is not None and self._proc.poll() is None:
            return self.server_info

        cmd = [
            sys.executable,
            "-m",
            "src.mcp_server",
            "--caller-group",
            self.caller_group,
        ]
        if self.db_path is not None:
            cmd.extend(["--db-path", str(self.db_path)])

        env = dict(os.environ)
        env["MCP_CALLER_GROUP"] = self.caller_group
        project_root = str(Path(__file__).resolve().parent.parent)

        self._proc = subprocess.Popen(
            cmd,
            cwd=project_root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

        self._stdout_queue = queue.Queue()
        self._reader_thread = threading.Thread(target=self._read_stdout_loop, daemon=True)
        self._reader_thread.start()

        init_result = self._request(
            "initialize",
            params={
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "docai-kyc-agent-client", "version": "1.0.0"},
            },
            timeout=self.startup_timeout,
        )
        self.protocol_version = init_result.get("protocolVersion", "")
        self.server_info = init_result.get("serverInfo", {})

        self._notify("notifications/initialized", params={})
        return self.server_info

    def _read_stdout_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                self._stdout_queue.put(line)
        finally:
            self._stdout_queue.put(None)

    def _notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
            raise MCPClientError("MCP-сервер не запущений.")
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params or {},
        }
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _request(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 5.0) -> Dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self.connect()
            assert self._proc is not None and self._proc.stdin is not None

            req_id = self._next_id
            self._next_id += 1

            payload = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params or {},
            }
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()

            while True:
                try:
                    raw_line = self._stdout_queue.get(timeout=timeout)
                except queue.Empty as exc:
                    # Перезапускаємо підвислий процес, щоб черга не залишилась десинхронізованою
                    self.close()
                    raise MCPToolTimeoutError(
                        f"MCP запит '{method}' перевищив таймаут ({timeout:.2f} с)."
                    ) from exc

                if raw_line is None:
                    stderr_out = ""
                    if self._proc.stderr is not None:
                        try:
                            stderr_out = self._proc.stderr.read()
                        except Exception:
                            stderr_out = ""
                    self.close()
                    raise MCPClientError(f"MCP-сервер несподівано завершив роботу. Stderr: {stderr_out}")

                line = raw_line.strip()
                if not line:
                    continue

                msg = json.loads(line)
                if msg.get("id") != req_id:
                    continue

                if "error" in msg:
                    err = msg["error"]
                    raise MCPClientError(f"JSON-RPC Error ({err.get('code')}): {err.get('message')}")

                return msg.get("result", {})

    def list_tools(self, timeout: float = 5.0) -> List[Dict[str, Any]]:
        """Отримує перелік доступних інструментів MCP-сервера (`tools/list`)."""
        res = self._request("tools/list", params={}, timeout=timeout)
        return res.get("tools", [])

    def call_tool(self, name: str, arguments: Dict[str, Any], timeout: float = 5.0) -> Dict[str, Any]:
        """
        Викликає інструмент на MCP-сервері (`tools/call`).
        Повертає структурований словник відповіді (з `structuredContent` або розпарсеного `content[0].text`)
        разом із мета-полем `_mcp_is_error`.
        """
        res = self._request(
            "tools/call",
            params={"name": name, "arguments": arguments},
            timeout=timeout,
        )
        is_error = bool(res.get("isError", False))

        if "structuredContent" in res and isinstance(res["structuredContent"], dict):
            data = dict(res["structuredContent"])
        else:
            content_blocks = res.get("content", [])
            text_val = content_blocks[0].get("text", "{}") if content_blocks else "{}"
            data = json.loads(text_val)

        data["_mcp_is_error"] = is_error
        return data

    def close(self) -> None:
        """Коректно завершує дочірній процес MCP-сервера."""
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            for stream in (self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            self._proc = None

    def __enter__(self) -> "MCPStdioClient":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
