"""Private single-owner access for HTTP pages and NiceGUI connections."""

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from secrets import token_urlsafe
from time import monotonic
from urllib.parse import parse_qs, urlsplit

from nicegui import Client
from nicegui.nicegui import sio
from socketio.exceptions import ConnectionRefusedError
from starlette.datastructures import Headers
from starlette.requests import Request, cookie_parser
from starlette.responses import HTMLResponse, PlainTextResponse, RedirectResponse

CONTROL_PATH = "/_portal/control"
VERSION_PATH = "/_portal/version"

COOKIE = "gomoku_ai_login"
BROWSER_AGE = 12 * 3600
OWNER = "research-owner"
LOGIN_PAGE = """<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>登入 · Gomoku AI</title><style>
body{font:1rem system-ui;background:#f5f5ef;color:#183c2e;margin:0;padding:24px}
main{max-width:420px;margin:10vh auto;background:#fffefa;padding:24px;border-radius:12px}
label,input,button{display:block;box-sizing:border-box;width:100%;margin-top:12px}
input,button{min-height:44px;padding:8px;font:inherit}button{background:#245441;color:white;border:0}
</style></head><body><main><h1>Gomoku AI</h1><p>Sign in to the local Gomoku demo.</p>
{message}<form action="/login" method="post"><label for="username">Local account</label>
<input id="username" type="text" name="username" value="research-owner" autocomplete="username" readonly>
<label for="secret">Local login key</label>
<input id="secret" name="secret" type="password" autocomplete="current-password"
       autocapitalize="none" autocorrect="off" spellcheck="false" required>
<button>登入</button></form></main></body></html>"""
EXPIRED_NOTICE = '<p role="status">登入已失效，可能是 Portal 已重啟或登入到期。請重新登入。</p>'


@dataclass(frozen=True)
class Grant:
    token: str
    origin: str
    expires: float
    owner: str = OWNER


class Access:
    def __init__(self, port: int, secret: str, clock=monotonic):
        if len(secret) < 32:
            raise ValueError("請設定至少 32 字元的 GOMOKU_AI_ACCESS_KEY。")
        self._secret_digest = sha256(secret.encode()).digest()
        self._clock = clock
        # Cookies are shared by hosts across ports; a Development login must not replace Production's.
        self.cookie_name = COOKIE if port == 8080 else f"{COOKIE}_{port}"
        self.origins = {f"127.0.0.1:{port}": f"http://127.0.0.1:{port}"}
        self._grants: dict[str, Grant] = {}
        self._failures: deque[float] = deque()

    def valid(self, grant: Grant | None) -> bool:
        return bool(grant and grant.expires > self._clock() and self._grants.get(grant.token) is grant)

    def get(self, token: str | None, origin: str) -> Grant | None:
        grant = self._grants.get(token) if token else None
        return grant if self.valid(grant) and grant.origin == origin else None

    def login(self, value: str, origin: str) -> Grant | None:
        now = self._clock()
        while self._failures and now - self._failures[0] >= 60:
            self._failures.popleft()
        if len(self._failures) >= 8:
            return None
        if not compare_digest(sha256(value.encode()).digest(), self._secret_digest):
            self._failures.append(now)
            return None
        self._grants = {token: grant for token, grant in self._grants.items() if grant.expires > now}
        if len(self._grants) >= 32:
            self._grants.pop(next(iter(self._grants)))
        grant = Grant(token_urlsafe(32), origin, now + BROWSER_AGE)
        self._grants[grant.token] = grant
        return grant

    def revoke(self, grant: Grant | None) -> None:
        if grant is not None:
            self._grants.pop(grant.token, None)


def page_grant(scope) -> Grant | None:
    return scope.get("portal.grant")


class PrivateAccess:
    def __init__(self, app, access: Access):
        self.app = app
        self.access = access

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        origin = self.access.origins.get(hosts[0]) if len(hosts) == 1 else None
        is_write = kind == "http" and scope["method"] not in ("GET", "HEAD")
        presented_origins = headers.getlist("origin")
        if not origin or ((is_write or kind == "websocket" or presented_origins)
                          and presented_origins != [origin]):
            if kind == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await PlainTextResponse("存取遭拒", status_code=403)(scope, receive, send)
            return
        request = Request(scope, receive) if kind == "http" else None
        if request is not None:
            token = request.cookies.get(self.access.cookie_name)
        else:
            token = cookie_parser(headers.get("cookie", "")).get(self.access.cookie_name)
        grant = self.access.get(token, origin)
        scope["portal.grant"] = grant
        scope["portal.origin"] = origin
        scope["portal.forwarded"] = any(
            key.lower().startswith((b"x-forwarded-", b"tailscale-")) or key.lower() == b"forwarded"
            for key, _ in scope["headers"]
        )
        path = scope["path"]

        async def private_send(message):
            if message["type"] == "http.response.start":
                message["headers"] = [
                    (key, value) for key, value in message["headers"]
                    if key.lower() not in (b"cache-control", b"referrer-policy", b"x-frame-options")
                ] + [(b"cache-control", b"no-store"), (b"referrer-policy", b"same-origin"),
                     (b"x-frame-options", b"DENY")]
            await send(message)

        if path == "/login" and request is not None:
            response = await self._signin(request, origin, grant)
        elif path == "/logout" and request is not None and request.method == "POST":
            self.access.revoke(grant)
            response = RedirectResponse("/login", status_code=303)
            response.delete_cookie(self.access.cookie_name, secure=origin.startswith("https:"),
                                   httponly=True, samesite="strict")
        elif grant is not None or (kind == "http" and path in (CONTROL_PATH, VERSION_PATH)):
            scope["headers"] = [
                (key, value) for key, value in scope["headers"]
                if not key.lower().startswith((b"x-forwarded-", b"tailscale-")) and key.lower() != b"forwarded"
            ]
            await self.app(scope, receive, private_send)
            return
        elif kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        elif request.method == "GET" and not path.startswith("/_nicegui"):
            response = RedirectResponse("/login?reason=expired" if token else "/login", status_code=303)
        else:
            response = PlainTextResponse("請先登入 Portal", status_code=401)
        await response(scope, receive, private_send)

    async def _signin(self, request: Request, origin: str, prior: Grant | None):
        if request.method == "GET":
            message = EXPIRED_NOTICE if request.query_params.get("reason") == "expired" else ""
            return HTMLResponse(LOGIN_PAGE.replace("{message}", message))
        if request.method != "POST":
            return PlainTextResponse("Method not allowed", status_code=405)
        if request.headers.get("content-type", "").split(";")[0] != "application/x-www-form-urlencoded":
            return PlainTextResponse("Invalid form", status_code=415)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 2048:
                return PlainTextResponse("Request too large", status_code=413)
            body.extend(chunk)
        fields = parse_qs(body.decode("utf-8", errors="replace"), max_num_fields=8) if body.count(b"&") < 8 else {}
        grant = self.access.login(fields.get("secret", [""])[0], origin)
        if grant is None:
            return HTMLResponse(LOGIN_PAGE.replace("{message}", '<p role="alert">登入失敗，請稍後再試。</p>'),
                                status_code=401)
        self.access.revoke(prior)
        response = RedirectResponse("/experiments/gomoku", status_code=303)
        response.set_cookie(self.access.cookie_name, grant.token, max_age=BROWSER_AGE, httponly=True,
                            secure=origin.startswith("https:"), samesite="strict")
        return response


def protect_nicegui(access: Access) -> None:
    """Bind NiceGUI 4.1.0 socket handshakes and events to the originating HTTP grant."""
    handlers = sio.handlers["/"]
    sio.eio.cors_allowed_origins = list(access.origins.values())

    def owns_document(sid, data, environ=None):
        if not isinstance(data, dict) or not isinstance(data.get("client_id"), str):
            return False
        client = Client.instances.get(data["client_id"])
        if client is None:
            return False
        try:
            document_grant = page_grant(client.request.scope)
        except RuntimeError:
            return False
        scope = (environ or sio.get_environ(sid) or {}).get("asgi.scope", {})
        return access.valid(document_grant) and page_grant(scope) is document_grant

    original_connect = handlers["connect"]
    original_handshake = handlers["handshake"]

    @sio.on("connect")
    async def connect(sid, environ, auth=None):
        query = {key: value[0] for key, value in parse_qs(environ.get("QUERY_STRING", "")).items()}
        if not owns_document(sid, query, environ):
            raise ConnectionRefusedError("Portal access denied")
        return await original_connect(sid, environ, auth)

    @sio.on("handshake")
    async def handshake(sid, data):
        return owns_document(sid, data) and await original_handshake(sid, data)

    def wrap(original):
        def guarded(sid, data):
            if owns_document(sid, data) and data["client_id"] in sio.rooms(sid):
                return original(sid, data)
            return None
        return guarded

    for event in ("event", "javascript_response", "ack", "log"):
        sio.on(event, wrap(handlers[event]))
