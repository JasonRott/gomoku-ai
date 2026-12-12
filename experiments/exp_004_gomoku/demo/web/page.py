"""Responsive NiceGUI adapter for a single local Gomoku board."""

import asyncio
from dataclasses import asdict, replace
import json
import logging
from pathlib import Path
from time import perf_counter

from nicegui import background_tasks, ui

from research_portal.access import Access, Grant
from research_portal.sessions import ExperimentSession, SessionStore

from ...core.policy import Decision
from ...core.board import DIRECTIONS
from ...final_integration.registry import Budget, DEMO_PRESETS as PRESETS, STRATEGIES, demo_variant, unavailable
from ..session import replay
from .artifacts import ArtifactError
from .game import ALIAS, NEURAL_LOCK, POLICIES, Game, Settings, View, _prepare_torch, calculate
from .budgets import limits, status as budget_status, timed
from .live import AUTO_PREVIEW_SECONDS, snapshot as analysis_snapshot
from .live_panel import EXPLANATION, evolution_panels, panel as live_panel, recorded_outcome
from .research import OPTIONS, analysis_panel, continuation_panel, rating_for, summary

LOG = logging.getLogger(__name__)
WORKER = asyncio.Lock()
LIST_ROUTE = "/experiments/gomoku"
EXPERIMENT_ID = "EXP-004"
SIDE = {1: "黑方", -1: "白方"}
COLUMNS = "ABCDEFGHIJKLMNO"
CLICK = """(event) => {
    const grid = document.querySelector('.gomoku-grid');
    emit({version: Number(grid.dataset.version), id: crypto.randomUUID()});
}"""
BOARD_CLICK = """(event) => {
    const cell = event.target.closest('button[data-action]');
    if (!cell) return;
    emit({version: Number(cell.closest('.gomoku-grid').dataset.version),
          id: crypto.randomUUID(), action: Number(cell.dataset.action)});
}"""


def coordinate(action: int) -> str:
    row, column = divmod(action, len(COLUMNS))
    return f"{COLUMNS[column]}{len(COLUMNS) - row}"


def playing_limits(policy, budget):
    strategy = STRATEGIES.get(ALIAS.get(policy,policy))
    return limits(asdict(budget)) if strategy and strategy.searches else "No Search"


def board_html(view: View, heat=None, recommendations=()) -> str:
    state = view.state
    wins = {r*state.size+c for row in range(state.size) for col in range(state.size) for dr,dc in DIRECTIONS
            if state.winner in (1,-1) and 0<=row+4*dr<state.size and 0<=col+4*dc<state.size
            and all(state.cells[(row+i*dr)*state.size+col+i*dc]==state.winner for i in range(5))
            for r,c in ((row+i*dr,col+i*dc) for i in range(5))}
    heat = heat or {}
    low, high = min(heat.values(),default=0),max(heat.values(),default=0)
    pieces = [f'<div class="gomoku-grid" data-version="{view.version}" data-ply="{view.ply}">']
    pieces.append('<span></span>')
    pieces.extend(f'<span class="gomoku-axis">{column}</span>' for column in COLUMNS)
    for action, stone in enumerate(state.cells):
        row, column = divmod(action, state.size)
        if column == 0:
            pieces.append(f'<span class="gomoku-axis">{state.size - row}</span>')
        edges = (
            ("top" if row == 0 else "bottom" if row == state.size - 1 else ""),
            ("left" if column == 0 else "right" if column == state.size - 1 else ""),
        )
        colour = {0: "empty", 1: "black", -1: "white"}[stone]
        label = f"{coordinate(action)} {SIDE.get(stone, '空位')}"
        classes = " ".join(("gomoku-cell", colour, *edges, "last" if action == state.last_move else "",
                            "winner" if action in wins else ""))
        value = heat.get(action)
        shade = "" if value is None else (
            f' title="{value:.6g}" style="--heat:{0.18+0.6*(value-low)/(high-low or 1):.3f}"')
        if action in recommendations and not stone:
            number = recommendations.index(action)+1
            side = "black" if state.player==1 else "white"
            label += f"，{SIDE[state.player]}推薦第 {number} 名"
            rank = f'<span class="gomoku-recommendation hint-{side}" aria-hidden="true">{number}</span>'
        else:
            rank = ""
        pieces.append(
            f'<button type="button" class="{classes}{" heat" if value is not None else ""}" '
            f'data-action="{action}" aria-label="{label}"{shade}>'
            f'<span class="gomoku-stone" aria-hidden="true"></span>{rank}</button>'
        )
    pieces.append("</div>")
    return "".join(pieces)


def describe(view: View) -> str:
    if not view.active:
        return "等待開始"
    if view.state.winner == 0:
        return "和局"
    if view.state.winner is not None:
        return f"{SIDE[view.state.winner]}獲勝"
    label = f"{SIDE[view.state.player]} · {OPTIONS.get(view.policy,view.policy)}"
    if view.working:
        return f"{label} · 決策處理中"
    if view.policy == "Human":
        return f"{label} · 等待落子"
    return f"{label} · 等待 Step 或 Auto Play"


def diagnostics(view: View) -> str:
    if view.last is None:
        return "首手落子後顯示診斷。"
    move = view.last
    result = f"{SIDE[move.player]} · {OPTIONS.get(move.policy,move.policy)} · {coordinate(move.action)}"
    q = move.diagnostics.get("q_values",{}).get(move.action)
    if q is not None:
        result += f" · Q = {q:.4f}"
    if "wall_seconds" in move.diagnostics:
        result += f" · {move.diagnostics['wall_seconds'] * 1000:.1f} ms"
    elif "candidates" in move.diagnostics:
        result += f" · {len(move.diagnostics['candidates'])} 個候選"
    return result


def gomoku_sessions(store: SessionStore[Game], access: Access, grant: Grant, unavailable: bool) -> None:
    def create():
        if not access.valid(grant):
            ui.navigate.to("/login")
            return
        try:
            session = store.create(grant, EXPERIMENT_ID, Game)
        except ValueError as exc:
            ui.notify(str(exc))
        else:
            ui.navigate.to(f"{LIST_ROUTE}?session={session.id}")

    with ui.element("section").classes("experiment-detail").props('aria-label="Gomoku 對局清單"'):
        ui.button("新增對局", on_click=create).props("no-caps unelevated data-session-new")
        if unavailable:
            ui.label("對局無法開啟，請從清單選擇或新增對局。").props('role="status"')
        entries = store.list(grant, EXPERIMENT_ID)
        if not entries:
            ui.label("目前沒有保存的 Gomoku 對局。").classes("intro-copy")
        for position, session in enumerate(entries, 1):
            view = session.game.view()
            config = view.settings
            description = (f"對局 {position} · {session.created.astimezone():%H:%M:%S} · {view.ply} 手"
                           f" · {config.black} / {config.white}")
            ui.link(description, f"{LIST_ROUTE}?session={session.id}").classes("back-link").props("data-session-link")
        ui.link("研究結果與正式排行榜","/experiments/gomoku/research").classes("back-link")


def gomoku_demo(device: str, store: SessionStore[Game], session: ExperimentSession[Game], grant: Grant) -> None:
    ui.add_css(Path(__file__).with_name("board.css"))
    game = session.game
    live = game.analysis
    live.session_id = session.id
    previous = game.view()
    client = ui.context.client
    controls = {}
    check_access=lambda:client.has_socket_connection and store.allowed(session,grant,client.id)

    def end_session():
        if store.end(session, grant, client.id):
            ui.navigate.to(LIST_ROUTE)

    with ui.row().classes("gomoku-session-actions"):
        ui.link("對局清單", LIST_ROUTE).classes("back-link")
        with ui.dialog() as confirm, ui.card():
            ui.label("結束這局會移除本次可接續的棋局。")
            with ui.row():
                ui.button("返回", on_click=confirm.close).props("flat no-caps")
                ui.button("確認結束", on_click=end_session).props("no-caps data-session-end-confirm")
        ui.button("結束對局", on_click=confirm.open).props("flat no-caps data-session-end")

    with ui.element("div").classes("gomoku-layout"):
        with ui.element("section").classes("gomoku-play").props('aria-label="Gomoku 棋盤"'):
            with ui.element("div").classes("gomoku-score"):
                status = ui.label(describe(previous)).classes("gomoku-turn").props('role="status"')
                with status:
                    ui.tooltip().bind_text_from(status,"text")
                count = ui.label("0 手").classes("gomoku-count")
            with ui.element("div").classes("gomoku-outcomes"):
                probability = [ui.label(f"{label} —") for label in ("黑勝","和棋","白勝")]
            position_score = ui.label("等待分析").classes("gomoku-estimate-source").tooltip(EXPLANATION)
            outcome_bar = ui.echart({"animationDurationUpdate":300,"xAxis":{"show":False,"min":0,"max":1},"yAxis":{"show":False,"type":"category"},
                "grid":{"top":0,"bottom":0,"left":0,"right":0},"series":[
                {"type":"bar","stack":"wdl","data":[0],"itemStyle":{"color":color}}
                for color in ("#202628","#bd9254","#f6efd9")]}).classes("gomoku-outcome-bar")
            board = ui.html(board_html(previous), sanitize=False).classes("gomoku-board")
        with ui.element("aside").classes("gomoku-side"):
            with ui.element("div").classes("gomoku-actions"):
                with ui.element("div").classes("gomoku-controls"):
                    for command, title in (
                        ("start", "Start"), ("step", "Step"), ("auto", "Auto Play"),
                        ("pause", "Pause"), ("undo", "Undo"), ("reset", "Reset"),
                    ):
                        button = ui.button(title, color=None).props(f"no-caps unelevated data-command={command}")
                        button.classes("gomoku-primary" if command == "start" else "gomoku-command")
                        button.on("click", lambda e, name=command: dispatch(name, e.args), js_handler=CLICK)
                        controls[command] = button
                with ui.element("div").classes("gomoku-action-status"):
                    playing_info = ui.label().classes("gomoku-playing-info")
                    with playing_info:
                        ui.tooltip().bind_text_from(playing_info,"text")
                    notice = ui.label().classes("gomoku-notice").props('role="status"')
                    with notice:
                        ui.tooltip().bind_text_from(notice,"text")
            with ui.expansion("對局設定", icon="tune").classes("gomoku-panel gomoku-setup") as setup_panel:
                choices = {k:k for k in POLICIES if k not in OPTIONS}
                for k,v in OPTIONS.items():
                    issue = unavailable(k,device)
                    choices[k] = v + (f" · {issue}" if issue else "")

                def seat(label, policy, initial_budget):
                    strategy = ui.select(choices,value=policy,label=f"{label}策略",with_input=True).props("dense").classes("w-full")
                    options = {**{key:timed(key,value) for key,value in PRESETS.items()},"Custom":"Custom"}
                    preset = ui.select(options,value="Custom" if initial_budget.seconds is None else
                                       next((k for k,v in PRESETS.items() if v == initial_budget.seconds),"Custom"),
                                       label=f"{label} Playing Budget").props("dense").classes("w-full gomoku-budget-select")
                    with ui.element("div").classes("gomoku-custom-limits") as custom_limits:
                        seconds = ui.number(f"{label} Seconds",value=initial_budget.seconds,min=.01,max=60).classes("w-full")
                        sims = ui.number(f"{label} Simulations",value=initial_budget.simulations,min=1,precision=0).classes("w-full")
                        nodes = ui.number(f"{label} Nodes",value=initial_budget.nodes,min=1,precision=0).classes("w-full")
                        depth = ui.number(f"{label} Depth",value=initial_budget.depth,min=1,max=225,precision=0).classes("w-full")
                    custom_limits.bind_visibility_from(preset,"value",lambda v:v=="Custom")
                    rating=ui.label("Unrated").classes("gomoku-seat-rating")
                    with ui.expansion("快速套用與進階設定").classes("gomoku-seat-more"):
                        plans = {
                            **{name:(f"latest-{demo_variant()}",seconds) for name,seconds in PRESETS.items()},
                            "Instant":("latest-tactical",PRESETS["Instant"]),
                            "Alternative":(f"t31701-{demo_variant()}",PRESETS["Standard"]),
                            "Classical":("ab-inc",PRESETS["Standard"]), "External":("rapfi-250615",PRESETS["Standard"]),
                        }
                        mode = ui.select({name:timed(name,seconds) for name,(_,seconds) in plans.items()},
                                         label=f"{label} Playing Preset").props("dense").classes("w-full gomoku-budget-select")
                        temp=ui.number("DDQN Prior Temperature",value=initial_budget.prior_temperature,min=.01,max=10).classes("w-full")
                        noise=ui.checkbox("PUCT Root Dirichlet Noise",value=initial_budget.noise)
                        sample=ui.checkbox("PUCT 依 Visits 抽樣",value=initial_budget.sample_visits)

                    def budget():
                        b = Budget(seconds=PRESETS.get(preset.value) if preset.value!="Custom" else seconds.value,
                                   simulations=int(sims.value) if preset.value=="Custom" and sims.value is not None else None,
                                   nodes=int(nodes.value) if preset.value=="Custom" and nodes.value is not None else None,
                                   depth=int(depth.value) if preset.value=="Custom" and depth.value is not None else None,
                                   prior_temperature=float(temp.value),noise=noise.value,sample_visits=sample.value)
                        selected = STRATEGIES.get(strategy.value)
                        if selected and selected.searches and preset.value=="Instant":
                            raise ValueError("Instant 使用原生 policy，請選擇 Raw 或其他無搜尋策略。")
                        if selected and selected.method in {"Alpha-Beta","Neural AB-P","Neural AB-PV","incremental-ab"} and not any(
                                x is not None for x in (b.seconds,b.nodes,b.depth)):
                            raise ValueError("Alpha-Beta 需要 Seconds、Nodes 或 Depth。")
                        if (b.noise or b.sample_visits) and selected and selected.method not in {"pure","enhanced","p0","pv","r2"}:
                            raise ValueError("探索開關僅適用於 PUCT。")
                        return b

                    def update_rating(_=None):
                        label = limits({key:widget.value for key,widget in
                                        (("seconds",seconds),("simulations",sims),("nodes",nodes),("depth",depth))},
                                       empty="set limits")
                        if preset.options["Custom"] != f"Custom ({label})":
                            preset.options["Custom"] = f"Custom ({label})"
                            preset.update()
                        try:
                            rating.set_text(rating_for(strategy.value,budget()))
                        except (TypeError,ValueError):
                            rating.set_text("Unrated")
                    for control in (strategy,preset,temp,noise,sample,seconds,sims,nodes,depth):
                        control.on_value_change(update_rating)
                    update_rating()
                    def restore(selected,b):
                        strategy.value=selected
                        preset.value=next((k for k,v in PRESETS.items() if b.seconds==v
                                           and b.nodes is None and b.depth is None and b.simulations is None),"Custom")
                        for control,value in zip((seconds,sims,nodes,depth,temp,noise,sample),
                                                 (b.seconds,b.simulations,b.nodes,b.depth,b.prior_temperature,
                                                  b.noise,b.sample_visits),strict=True):
                            control.value=value
                    def apply_mode(event):
                        if event.value in plans:
                            key,limit = plans[event.value]
                            restore(key,Budget(seconds=limit))
                            mode.value = None
                    mode.on_value_change(apply_mode)
                    return strategy,budget,(strategy,preset,seconds,sims,nodes,depth,temp,noise,sample,mode),restore

                with ui.tabs().props("dense align=justify no-caps").classes("gomoku-seat-tabs") as seats:
                    black_tab = ui.tab("black",label="黑方")
                    white_tab = ui.tab("white",label="白方")
                with ui.tab_panels(seats,value=black_tab,animated=False).classes("gomoku-seat-panels"):
                    with ui.tab_panel(black_tab).classes("gomoku-seat"):
                        black,black_budget,black_fields,restore_black = seat("黑方",previous.settings.black,previous.settings.black_budget)
                    with ui.tab_panel(white_tab).classes("gomoku-seat"):
                        white,white_budget,white_fields,restore_white = seat("白方",previous.settings.white,previous.settings.white_budget)
                if not previous.active and previous.ply==0:
                    default = f"latest-{demo_variant()}"
                    if unavailable(default,device) is None:
                        restore_white(default,Budget(seconds=PRESETS["Standard"]))
                    else:
                        restore_white("latest-tactical" if unavailable("latest-tactical",device) is None else "pattern",Budget())
                with ui.expansion("共用設定").classes("gomoku-seat-more"):
                    seed = ui.input("Seed", value=str(previous.settings.seed)).props("dense inputmode=numeric").classes("w-full")
            evolution_layout,render_evolution = evolution_panels(coordinate)
            with ui.expansion("Policy Diagnostics", icon="query_stats").classes("gomoku-panel"):
                detail = ui.label(diagnostics(previous))
                numbers = ui.code("{}",language="json").classes("w-full")
                ui.label(f"{device.upper()} · Q、Prior、Visits 與模型估值各有不同尺度。").classes("gomoku-muted")
            render_analysis, history_text = live_panel(live,coordinate)
            with ui.expansion("初始局面／Save／Load／Replay",icon="history").classes("gomoku-panel"):
                with ui.column().classes("w-full gomoku-initial-position") as initial_position:
                    positions = ui.input("初始座標，如 H8 I8").classes("w-full")
                    document = ui.textarea("貼上合法棋譜 JSON").classes("w-full")
                replayed = ui.html("",sanitize=False).classes("gomoku-board replay-board")
                replay_info = ui.label("N/A").classes("gomoku-budget-text")
                with ui.row().classes("gomoku-controls"):
                    ui.button("Save",on_click=lambda:ui.download.content(json.dumps(game.record(),ensure_ascii=False),
                                                                        "gomoku.json") if check_access() else None)
                    load_button = ui.button("Load",on_click=lambda:load_position(False))
                    starting_position_button = ui.button("套用初始棋面",on_click=lambda:load_position(True))
                    ui.button("Replay",on_click=lambda:show_replay())
                slider=ui.slider(min=0,max=225,step=1,value=0).classes("w-full")
                slider.set_visibility(False)
                slider.on_value_change(lambda _:replay_at())
            comparison = ui.html("",sanitize=False).classes("gomoku-board research-board")
            analysis_stop = analysis_panel(game,check_access,WORKER,store,device,coordinate,
                                           lambda state,heat: comparison.set_content(
                                               board_html(replace(game.view(),state=state),heat)))
            continuation_stop = continuation_panel(game,check_access,WORKER,store,device)

    replay_moves = []
    last_render = last_estimate = None

    def clear_evaluation():
        nonlocal last_estimate
        last_estimate = None
        for label, item in zip(("黑勝","和棋","白勝"),probability,strict=True):
            item.set_text(f"{label} —")
        position_score.set_text("等待分析")
        for series in outcome_bar.options["series"]:
            series["data"] = [0]
        outcome_bar.update()

    def replay_at():
        count = int(slider.value)
        state = replay(dict(schema=1,size=15,seed=game.view().settings.seed,moves=replay_moves[:count])).snapshot()
        replayed.set_content(board_html(replace(game.view(),state=state,ply=count)))
        frame = live.history.get(count-1)
        record = next((r for r in game.record()["decisions"] if r["ply"]==count-1),None)
        identity = (record or {}).get("diagnostics",{}).get("strategy",{})
        spec = identity.get("budget")
        policy = STRATEGIES.get(identity.get("id", ""))
        recorded_budget = "No Search" if policy and not policy.searches else limits(spec) if spec is not None else "N/A"
        replay_info.set_text(("Playing Budget: " + recorded_budget)
                             + " · " + history_text(frame))

    def show_replay():
        if check_access():
            replay_moves[:] = game.trajectory()
            slider.props(f"max={max(1,len(replay_moves))}")
            slider.value = len(replay_moves)
            slider.set_visibility(True)
            replay_at()

    def load_position(typed):
        from uuid import uuid4
        if not check_access():
            return
        try:
            if typed:
                moves=[]
                for cell in positions.value.upper().replace(","," ").split():
                    if len(cell) not in (2,3) or cell[0] not in COLUMNS or not 1<=int(cell[1:])<=15:
                        raise ValueError("座標須為 A1 到 O15。")
                    moves.append((15-int(cell[1:]))*15+COLUMNS.index(cell[0]))
                settings=Settings(black.value,white.value,int(seed.value),black_budget(),white_budget())
                data=dict(schema=1,size=15,moves=moves,seed=settings.seed)
            else:
                if len(document.value)>4_000_000:
                    raise ValueError("棋譜 JSON 應小於 4 MB。")
                data=json.loads(document.value)
                settings=None
            if game.command("load",game.view().version,str(uuid4()),settings=settings,action=data):
                clear_evaluation()
        except (TypeError,ValueError) as exc:
            notice.set_text(str(exc))
            notice.set_visibility(True)
            return
        applied=game.view().settings
        restore_black(applied.black,applied.black_budget)
        restore_white(applied.white,applied.white_budget)
        refresh(force=True)

    def refresh(*, force=False):
        nonlocal previous
        view = game.view()
        if view == previous and not force:
            return
        if view.version != previous.version:
            board.set_content(board_html(view))
        previous = view
        status.set_text(describe(view))
        count.set_text(f"{view.ply} 手")
        notice.set_text(view.notice)
        notice.set_visibility(bool(view.notice))
        detail.set_text(diagnostics(view))
        numbers.set_content(json.dumps(summary(Decision(view.last.action,view.last.diagnostics),coordinate),
                                       ensure_ascii=False,indent=2) if view.last else "{}")
        for field in (*black_fields,*white_fields,seed):
            field.set_enabled(not view.active)
        if view.active:
            black.value, white.value, seed.value = view.settings.black, view.settings.white, str(view.settings.seed)
        playable = view.active and view.state.winner is None
        setup_panel.set_visibility(not view.active)
        for item in (initial_position,load_button,starting_position_button,controls["start"]):
            item.set_visibility(not view.active)
        evolution_layout.set_visibility(view.active)
        controls["start"].set_enabled(not view.active)
        controls["step"].set_enabled(playable and view.policy != "Human" and not view.auto and not view.working)
        controls["auto"].set_enabled(playable and not view.working and not view.auto)
        controls["pause"].set_enabled(view.auto or view.working)
        controls["undo"].set_enabled(view.ply>0)
        controls["reset"].set_enabled(view.active)

    def dispatch(name, payload):
        if not store.allowed(session, grant, client.id) or not isinstance(payload, dict):
            return
        version, request_id = payload.get("version"), payload.get("id")
        if type(version) is not int or not isinstance(request_id, str) or len(request_id) != 36:
            return
        settings = None
        if name == "start":
            try:
                settings = Settings(black.value, white.value, int(seed.value),black_budget(),white_budget())
                for policy in (settings.black,settings.white):
                    if policy in STRATEGIES and (issue := unavailable(policy,device)):
                        raise ValueError(f"{STRATEGIES[policy].label} · {issue}")
            except (TypeError, ValueError) as exc:
                notice.set_text(str(exc))
                notice.set_visibility(True)
                return
        if game.command(name,version,request_id,settings=settings,action=payload.get("action")) and name=="reset":
            analysis_stop.set()
            continuation_stop.set()
            replay_moves.clear()
            slider.set_visibility(False)
            replayed.set_content("")
            comparison.set_content("")
            clear_evaluation()
            render_evolution(None,[],[],0,())
            render_analysis(None,None,"Stopped",False)
        refresh()

    async def execute(job):
        final = None
        async with WORKER:
            if job.cancelled.is_set() or not store.live(session):
                return
            try:
                with store.computing():
                    def publish(result, complete=False):
                        if job.cancelled.is_set() or not live.uses_playing_telemetry(job):
                            return None
                        root = analysis_snapshot(job.state,job.moves,job.version,perf_counter()-job.started,result,
                                                 complete,"Playing Engine Telemetry",job.budget.seconds,strategy=job.policy)
                        return root if game.publish_playing(job,root) else None

                    decision = await asyncio.to_thread(calculate,job,device,publish if live.uses_playing_telemetry(job) else None)
                    final = publish(decision,True)
            except ArtifactError as exc:
                LOG.warning("Gomoku artifact error", exc_info=True)
                if store.live(session):
                    game.finish(job, None, str(exc))
                return
            except Exception:
                LOG.exception("Gomoku strategy failed")
                if store.live(session):
                    game.finish(job, None, "策略執行失敗，請重設或重試。")
                return
        if final and final.recommended and game.view().auto:
            deadline = perf_counter() + AUTO_PREVIEW_SECONDS
            while perf_counter() < deadline and not job.cancelled.is_set() and live.uses_playing_telemetry(job):
                await asyncio.sleep(.05)
        if store.live(session):
            game.finish(job, decision)

    def auto_preview(view):
        budget = view.settings.black_budget if view.state.player == 1 else view.settings.white_budget
        return (view.active and view.auto and not view.working and view.state.winner is None
                and view.policy != "Human" and not live.can_relay(view.policy,budget) and live.mode != "off")

    async def pump():
        if not client.has_socket_connection:
            return
        if not store.allowed(session, grant, client.id):
            timer.deactivate()
            ui.navigate.to(LIST_ROUTE)
            return
        view = game.view()
        if auto_preview(view) and live.defer_auto(game.trajectory(),now=perf_counter()):
            return
        job = game.claim()
        refresh()
        if job is not None:
            # The worker keeps its slot until the underlying computation returns,
            # even if a page timer is cancelled while waiting.
            await asyncio.shield(background_tasks.create(execute(job)))
            if client.has_socket_connection and store.allowed(session, grant, client.id):
                refresh()

    async def analyse(work):
        try:
            with store.computing():
                await asyncio.to_thread(live.run,work,device,blocked=WORKER.locked,gpu_lock=NEURAL_LOCK,prepare=_prepare_torch)
        except Exception as exc:
            LOG.warning("Live Gomoku analysis failed",exc_info=True)
            live.finished(work,f"Unavailable · {exc}")

    def analysis_tick():
        nonlocal last_render,last_estimate
        if not check_access():
            return
        view = game.view()
        position = game.trajectory()
        playing = game.playing_job()
        relay = live.uses_playing_telemetry(playing)
        preview = auto_preview(view)
        ready = view.active and (view.ply > 0 or relay or preview)
        if ready:
            work = live.claim(position,view.state,view.settings.seed,playing=playing is not None,preview=preview)
            if work is not None:
                background_tasks.create(analyse(work))
        with live.lock:
            root = live.latest if ready and live.mode!="off" and live.latest and live.latest.position==position else None
            work,phase = live.work,live.status
            frames = [live.history[ply] for ply in sorted(live.history)]
            series = list(live.series) if root else []
        if playing:
            completed = root and root.complete and root.source=="Playing Engine Telemetry" and root.job==playing.version
            elapsed = root.elapsed if completed else perf_counter()-playing.started
            spec = playing_limits(playing.policy,playing.budget)
            seconds = playing.budget.seconds if spec!="No Search" else None
            playing_info.set_text(budget_status("Playing",elapsed,seconds) +
                                  (f" · {spec}" if seconds is None else "") + (" · 推薦預覽" if completed else ""))
        else:
            playing_info.set_text(f"Playing Budget · 黑 {playing_limits(view.settings.black,view.settings.black_budget)} · "
                                  f"白 {playing_limits(view.settings.white,view.settings.white_budget)}"
                                  if view.active else "")
        actions = render_analysis(root,work,phase,ready)
        render_evolution(root,series,frames,view.ply,actions)
        render = (view.version,actions)
        if render!=last_render:
            board.set_content(board_html(view,recommendations=actions))
            last_render = render
        result,source = root.supported_outcome() if root else (None,None)
        if result:
            row = result.black_view(view.state.player)
            last_estimate = position,row,source
        elif not ready or live.mode=="off" or (last_estimate and position[:len(last_estimate[0])]!=last_estimate[0]):
            last_estimate = None
        if last_estimate is None and ready and live.mode!="off":
            for frame in reversed(frames):
                before = tuple(frame["position"])
                if position[:len(before)]==before and (row := recorded_outcome(frame,supported=True)) is not None:
                    last_estimate = before,row,"歷史估值"
                    break
        if last_estimate:
            estimated_position,row,source = last_estimate
            for label,item,value in zip(("黑勝","和棋","白勝"),probability,row,strict=True):
                item.set_text(f"{label} {value:.1%}")
            position_score.set_text(f"沿用第 {len(estimated_position)} 手估值" if estimated_position!=position else source)
        else:
            row = (0.,0.,0.)
            for label,item in zip(("黑勝","和棋","白勝"),probability,strict=True):
                item.set_text(f"{label} —")
            position_score.set_text("分析關閉" if live.mode=="off" else "等待本局面分析" if ready else "等待第一子")
        if [series["data"][0] for series in outcome_bar.options["series"]]!=list(row):
            for series,value in zip(outcome_bar.options["series"],row,strict=True):
                series["data"]=[value]
            outcome_bar.update()

    board.on("click", lambda e: dispatch("move", e.args), js_handler=BOARD_CLICK)
    timer = ui.timer(0.16, pump)
    ui.timer(.2, analysis_tick)
    client.on_connect(lambda: store.attach(session, grant, client.id))

    def disconnected():
        if not client.has_socket_connection:
            analysis_stop.set()
            continuation_stop.set()
            store.detach(session, client.id)

    client.on_disconnect(disconnected)
    client.on_delete(lambda: store.detach(session, client.id))
    refresh(force=True)
