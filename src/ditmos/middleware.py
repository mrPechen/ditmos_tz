"""ASGI-middleware для ограничения размера тела запроса до multipart-парсинга."""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable


class BodySizeLimitMiddleware:
    """Считает фактические полученные байты и отвечает 413 до тяжёлого парсинга."""

    def __init__(self, app: Callable[..., Awaitable[None]], max_bytes: int) -> None:
        self.app = app
        self.max_bytes = int(max_bytes)

    async def _send_413(
        self, send: Callable[[dict[str, Any]], Awaitable[None]]
    ) -> None:
        """Отправить минимальный JSON-ответ 413."""
        payload = json.dumps(
            {"detail": f"payload too large: limit {self.max_bytes} bytes"}
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        """Проверить Content-Length и фактически пришедшие байты до входа в FastAPI."""
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        # === ШАГ 1: Быстрая проверка заявленного Content-Length ===
        headers = dict(scope.get("headers") or [])
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_bytes:
                    await self._send_413(send)
                    return
            except (TypeError, ValueError):
                pass

        method = str(scope.get("method", "GET")).upper()
        # Для запросов без тела не читаем поток, чтобы не ждать лишний http.request.
        if method in {"GET", "HEAD", "OPTIONS"} and (content_length in (None, b"0")):
            await self.app(scope, receive, send)
            return

        # === ШАГ 2: Буферизуем тело с жёстким лимитом до передачи во FastAPI ===
        chunks: list[bytes] = []
        received = 0
        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                # Клиент отключился: отдаём приложению событие disconnect без тела.
                await self.app(scope, _single_message_receive(message), send)
                return
            if msg_type != "http.request":
                continue
            body = message.get("body", b"") or b""
            received += len(body)
            if received > self.max_bytes:
                await self._send_413(send)
                return
            chunks.append(body)
            if not message.get("more_body", False):
                break

        buffered_body = b"".join(chunks)
        delivered = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {
                    "type": "http.request",
                    "body": buffered_body,
                    "more_body": False,
                }
            return await receive()

        # === ШАГ 3: Передаём буферизованное тело в приложение ===
        await self.app(scope, replay_receive, send)


def _single_message_receive(
    message: dict[str, Any],
) -> Callable[[], Awaitable[dict[str, Any]]]:
    """Создать receive, который один раз отдаёт заранее полученное сообщение."""

    delivered = False

    async def _receive() -> dict[str, Any]:
        nonlocal delivered
        if not delivered:
            delivered = True
            return message
        return {"type": "http.disconnect"}

    return _receive
