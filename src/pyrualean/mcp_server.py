# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""In-process streamable-HTTP MCP server over an :class:`ArmToolkit`.

Adapted from RPent's ``HttpMcpServer`` (same wire behaviour: a lowlevel MCP
``Server`` served by uvicorn on a background thread) with two differences:
it does not import RPent, and every tool is published with MCP annotations
so an agent runtime can apply its tool-approval policy without a human or a
reviewer model in the loop.
"""

from __future__ import annotations

import asyncio
import hmac
import socket
import threading
import time
from typing import Any

SERVER_NAME = "pyrualean"


def _result_to_mcp(result: Any) -> tuple[list[Any], bool]:
    from mcp import types

    blocks = getattr(result, "content_blocks", None)
    if blocks is None:
        return [types.TextContent(type="text", text=str(result))], False
    out: list[Any] = []
    for block in blocks:
        if block.get("type") == "text":
            out.append(types.TextContent(type="text", text=block.get("text", "")))
        elif block.get("type") == "image":
            src = block.get("source", {})
            out.append(
                types.ImageContent(
                    type="image",
                    data=src.get("data", ""),
                    mimeType=src.get("media_type", "image/png"),
                )
            )
    payload = getattr(result, "result", None)
    is_error = isinstance(payload, dict) and bool(payload.get("error"))
    return out, is_error


async def _execute_tool(toolkit: Any, name: str, arguments: dict[str, Any]) -> Any:
    """A cancelled request does not mean its Python worker has stopped.

    Keep the executor future alive, interrupt the backend through its owner,
    and wait for both the interrupt and the actual worker before propagating
    cancellation. In particular, never retry a possibly executed action.
    """
    loop = asyncio.get_running_loop()
    worker = loop.run_in_executor(None, toolkit.execute_tool, name, arguments)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        import anyio

        # MCP runs inside AnyIO cancellation scopes. Shield those as well as
        # the executor future, otherwise repeated cancellation can starve the
        # event loop that must deliver the worker's completion.
        with anyio.CancelScope(shield=True):
            cancel = getattr(toolkit, "cancel", None)
            interrupt = loop.run_in_executor(None, cancel) if callable(cancel) else None
            for future in (interrupt, worker):
                if future is None:
                    continue
                while not future.done():
                    try:
                        await asyncio.shield(future)
                    except asyncio.CancelledError:
                        continue
                    except BaseException:
                        break
                # RobotSurface retains backend cancellation failures.
                if not future.cancelled():
                    future.exception()
        raise


def _build_asgi_app(
    toolkit: Any, *, annotations: dict[str, Any] | None, token: str | None = None
) -> Any:
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    app: Server = Server(SERVER_NAME, version="0.2.0")
    lock = asyncio.Lock()

    @app.list_tools()
    async def _list_tools() -> list[types.Tool]:
        tools = []
        for spec in toolkit.get_tools_spec():
            kwargs: dict[str, Any] = {
                "name": str(spec["name"]),
                "description": str(spec.get("description", "")),
                "inputSchema": spec.get("input_schema", {"type": "object"}),
            }
            if annotations:
                kwargs["annotations"] = types.ToolAnnotations(**annotations)
            tools.append(types.Tool(**kwargs))
        return tools

    @app.call_tool(validate_input=not getattr(toolkit, "validates_arguments", False))
    async def _call_tool(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        lookup = name
        if not getattr(toolkit, "validates_arguments", False) and name.startswith("mcp__"):
            lookup = name.split("__")[-1]
        async with lock:
            result = await _execute_tool(toolkit, lookup, arguments)
        content, is_error = _result_to_mcp(result)
        kwargs: dict[str, Any] = {"content": content, "isError": is_error}
        structured = getattr(result, "structured_content", None)
        if structured is not None:
            kwargs["structuredContent"] = structured
        return types.CallToolResult(**kwargs)

    manager = StreamableHTTPSessionManager(app=app, stateless=True, json_response=True)

    async def asgi(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while True:
                event = await receive()
                if event["type"] == "lifespan.startup":
                    async with manager.run():
                        await send({"type": "lifespan.startup.complete"})
                        shutdown = await receive()
                        if shutdown["type"] != "lifespan.shutdown":
                            break
                        await send({"type": "lifespan.shutdown.complete"})
                    break
                if event["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    break
            return
        if scope["type"] == "http":
            if token is not None:
                headers = scope.get("headers", [])
                credentials = [v for k, v in headers if k.lower() == b"authorization"]
                authorized = len(credentials) == 1 and hmac.compare_digest(
                    credentials[0], ("Bearer " + token).encode("ascii")
                )
                # Browser origins are not clients of this process-owned API.
                origin = any(k.lower() == b"origin" for k, _ in headers)
                if not authorized or origin:
                    await send({
                        "type": "http.response.start",
                        "status": 403 if origin else 401,
                        "headers": [(b"content-type", b"text/plain"),
                                    (b"www-authenticate", b"Bearer")],
                    })
                    await send({"type": "http.response.body", "body": b"Unauthorized"})
                    return
            await manager.handle_request(scope, receive, send)

    return asgi




class ArmMcpServer:
    """Serve an :class:`ArmToolkit` over streamable HTTP on a daemon thread."""

    def __init__(
        self,
        toolkit: Any,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        annotations: dict[str, Any] | None = None,
        token: str | None = None,
    ) -> None:
        self._toolkit = toolkit
        self._host = host
        self._port = port
        self._annotations = annotations
        self._token = token
        self._socket: socket.socket | None = None
        self._server: Any = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host = f"[{self._host}]" if ":" in self._host else self._host
        return f"http://{host}:{self._port}/mcp/"

    def start(self, *, ready_timeout_s: float = 30.0) -> str:
        import httpx
        import uvicorn

        if self._thread is not None:
            raise RuntimeError("MCP server has already been started")
        app = _build_asgi_app(
            self._toolkit, annotations=self._annotations, token=self._token
        )
        family = socket.AF_INET6 if ":" in self._host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        self._socket = sock
        try:
            sock.bind((self._host, self._port))
            sock.listen(128)
            self._port = int(sock.getsockname()[1])
            config = uvicorn.Config(
                app, host=self._host, port=self._port, log_level="warning", access_log=False
            )
            self._server = uvicorn.Server(config)
            self._thread = threading.Thread(
                target=self._server.run, kwargs={"sockets": [sock]}, daemon=True, name="arm-mcp"
            )
            self._thread.start()
            body = {
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "pyrualean-readiness", "version": "1"},
                },
            }
            headers = {"Accept": "application/json, text/event-stream"}
            if self._token is not None:
                headers["Authorization"] = "Bearer " + self._token
            deadline = time.monotonic() + ready_timeout_s
            with httpx.Client(timeout=1.0, trust_env=False) as client:
                while time.monotonic() < deadline:
                    try:
                        response = client.post(self.url, json=body, headers=headers)
                    except httpx.TransportError:
                        if not self._thread.is_alive():
                            raise RuntimeError("MCP server exited before readiness") from None
                        time.sleep(0.02)
                        continue
                    if response.is_success and "result" in response.json():
                        return self.url
                    raise RuntimeError(f"MCP server not ready: {response.status_code}")
            raise TimeoutError("MCP server readiness timed out")
        except BaseException:
            self.stop()
            raise

    def stop(self, *, timeout_s: float = 5.0) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            if self._thread.is_alive():
                raise TimeoutError("MCP server did not stop; resources are still live")
        if self._socket is not None:
            self._socket.close()
            self._socket = None


__all__ = ["ArmMcpServer", "SERVER_NAME"]
