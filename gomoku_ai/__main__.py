"""Local Gomoku web demo. The game controller and strategies are shared with the experiments."""

from argparse import ArgumentParser
import os
from pathlib import Path
from secrets import token_urlsafe

from nicegui import app, ui
from starlette.requests import Request
from starlette.responses import PlainTextResponse, RedirectResponse

from research_portal.access import Access, PrivateAccess, page_grant, protect_nicegui
from research_portal.sessions import SessionStore


def main():
    parser = ArgumentParser(description="Run the Gomoku AI research demo on loopback.")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--models", type=Path, default=Path(os.environ.get("GOMOKU_AI_MODELS", "models")))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    os.environ["GOMOKU_AI_MODELS"] = str(args.models.resolve())
    from experiments.exp_004_gomoku.demo.web.dashboard import dashboard
    from experiments.exp_004_gomoku.demo.web.page import gomoku_demo, gomoku_sessions

    secret = os.environ.get("GOMOKU_AI_ACCESS_KEY")
    if not secret:
        secret = token_urlsafe(32)
        print(f"Temporary local login key: {secret}", flush=True)
    access = Access(args.port, secret)
    protect_nicegui(access)
    app.add_middleware(PrivateAccess, access=access)
    sessions = SessionStore(access.valid)
    ui.add_css((Path(__file__).resolve().parent.parent / "research_portal/portal.css").read_text(encoding="utf-8"),
               shared=True)

    @ui.page("/")
    def home():
        return RedirectResponse("/experiments/gomoku", status_code=303)

    @ui.page("/experiments/gomoku")
    def play(request: Request):
        grant = page_grant(request.scope)
        if grant is None:
            return PlainTextResponse("Sign in to open the local demo.", status_code=401)
        session_id = request.query_params.get("session")
        selected = sessions.find(grant, "EXP-004", session_id) if session_id else None
        if session_id and selected is None:
            return RedirectResponse("/experiments/gomoku?status=unavailable", status_code=303)
        ui.page_title("Gomoku AI")
        with ui.element("main").classes("portal-main"):
            with ui.element("h1"):
                ui.label("Gomoku AI")
            ui.link("Research results", "/experiments/gomoku/research")
            if selected is None:
                gomoku_sessions(sessions, access, grant, request.query_params.get("status") == "unavailable")
            else:
                gomoku_demo(args.device, sessions, selected, grant)

    @ui.page("/experiments/gomoku/research")
    def research(request: Request):
        if page_grant(request.scope) is None:
            return PlainTextResponse("Sign in to open the local demo.", status_code=401)
        ui.page_title("Gomoku AI Research")
        with ui.element("main").classes("portal-main"):
            ui.link("Back to play", "/experiments/gomoku")
            dashboard()

    ui.run(host="127.0.0.1", port=args.port, reload=False, show=False, proxy_headers=False,
           title="Gomoku AI", language="zh-TW")


if __name__ == "__main__":
    main()
