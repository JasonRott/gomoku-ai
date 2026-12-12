"""NiceGUI presentation for the session's read-only analysis controller."""

from dataclasses import asdict
from time import perf_counter

from nicegui import ui

from ...final_integration.registry import STRATEGIES
from .budgets import CONTINUOUS_LIMITS, FIXED_PRESETS, limits, status, timed
from .live import LOW_SUPPORT, POLICY, SIMULATION_CAP, WALL_CAP
from .probabilities import estimate

EXPLANATION = "Uncalibrated, heuristic W/D/L decomposition of search value. Exact / Proven applies only to a verified outcome."
OUTCOMES = ("黑勝", "和棋", "白勝")
OUTCOME_COLORS = ("#1e4944", "#947327", "#6873a4")
STONE_SIDE = {1: "黑方", -1: "白方"}


def recommendations(root, side="both"):
    if root is None or not root.recommended or side not in ("both",str(root.player)):
        return ()
    lead, *other = root.recommended
    if root.opening_only or root.exact is not None or root.simulations==0:
        return (lead,)
    visits, q = dict(root.visits),dict(root.q)
    if visits.get(lead,0)<LOW_SUPPORT or estimate(q.get(lead),len(root.position)) is None:
        return ()
    threshold = max(LOW_SUPPORT, .10*visits[lead])
    return (lead,*(a for a in other if visits.get(a,0)>=threshold and estimate(q.get(a),len(root.position)) is not None
                   and q[lead]-q[a]<=.20))


def recorded_outcome(frame, *, supported=False):
    ply = len(frame["position"])
    lead = next(iter(frame.get("recommended",())),None)
    if supported and frame.get("exact") is None and (
        frame.get("simulations",0)<LOW_SUPPORT or dict(frame.get("visits",())).get(lead,0)<LOW_SUPPORT
    ):
        return None
    q = dict(frame.get("q",())).get(lead,frame.get("neural_value"))
    result = estimate(q,ply,exact=frame.get("exact"))
    return result.black_view(frame["player"]) if result is not None else None


def game_evolution(frames, ply):
    values = {}
    for frame in frames:
        index = len(frame["position"])
        result = recorded_outcome(frame)
        if result is not None and index<=ply:
            values[index] = tuple(100*p for p in result)
    pairs = [(left,right) for left,right in zip(sorted(values),sorted(values)[1:]) if right-left>1]
    return [
        {"type":"line","name":name,"color":color,"symbolSize":3,"showSymbol":True,
         "connectNulls":False,"data":[[i,values[i][metric] if i in values else None] for i in range(ply+1)],
         "markLine":{"silent":True,"symbol":["none","none"],"label":{"show":False},
                     "lineStyle":{"type":"dashed","opacity":.5,"color":color},
                     "data":[[{"coord":[left,values[left][metric]]},{"coord":[right,values[right][metric]]}]
                             for left,right in pairs]}}
        for metric,(name,color) in enumerate(zip(OUTCOMES,OUTCOME_COLORS,strict=True))]


def evolution_panels(coordinate):
    axes = {"grid":{"top":24,"bottom":25,"left":37,"right":12},
            "legend":{"top":0,"itemWidth":11,"itemHeight":7,"textStyle":{"fontSize":9}},
            "tooltip":{"trigger":"axis"},"animation":False}
    with ui.element("div").classes("gomoku-evolution-grid") as layout:
        with ui.column().classes("gomoku-evolution-card"):
            with ui.row().classes("gomoku-evolution-heading"):
                ui.label("Search Evolution")
                metric = ui.select({"win":"勝率","q":"Q","visits":"Visits","rank":"順位"},value="win").props("dense borderless")
            search = ui.echart(axes | {"xAxis":{"type":"value"},"yAxis":{"type":"value"},"series":[]}).classes("gomoku-evolution-chart")
            search_note = ui.label("等待本局面分析").classes("gomoku-evolution-note")
        with ui.column().classes("gomoku-evolution-card"):
            ui.label("Game Evolution").classes("gomoku-evolution-heading")
            history = ui.echart(axes | {"xAxis":{"type":"value"},"yAxis":{"type":"value"},"series":[]}).classes("gomoku-evolution-chart")
            ui.label("虛線 · 無本手資料").classes("gomoku-evolution-note").tooltip(
                "僅連接前後有分析的手數，不填入新的估值。")

    search_key = history_key = None

    def render(root, series, frames, ply, actions):
        nonlocal search_key, history_key
        key = (id(series[-1]) if series else None,actions,metric.value)
        if key != search_key:
            search_key = key
            axis = {"type":"value","splitNumber":3,"min":None,"max":None,"inverse":False,
                    "interval":None,"axisLabel":{"formatter":"{value}"}}
            if metric.value=="win":
                axis.update(min=0,max=100,interval=50,axisLabel={"formatter":"{value}%"})
            elif metric.value=="q":
                axis.update(min=-1,max=1)
            elif metric.value=="rank":
                axis.update(min=1,max=3,interval=1,inverse=True)
            def score(frame,action):
                if metric.value=="visits":
                    return dict(frame.visits).get(action)
                if metric.value=="rank":
                    return frame.recommended.index(action)+1 if action in frame.recommended else None
                q = dict(frame.q).get(action)
                if metric.value=="q":
                    return q
                result = estimate(q,len(frame.position))
                return 100*result.win if result is not None else None
            search.options.update(xAxis={"type":"value","min":0,"splitNumber":3,"axisLabel":{"formatter":"{value}s"}},
                                  yAxis=axis,series=[{"type":"line","name":coordinate(a),"showSymbol":False,
                                                     "data":[[round(f.elapsed,2),score(f,a)] for f in series]}
                                                    for a in actions])
            search.update()
            search_note.set_text(f"{STONE_SIDE[root.player]} · 目前局面" if root and actions else "等待本局面分析")
        key = (ply,tuple((len(frame["position"]),id(frame)) for frame in frames))
        if key != history_key:
            history_key = key
            history.options.update(xAxis={"type":"value","min":0,"max":max(1,ply),"minInterval":1,"splitNumber":4},
                                   yAxis={"type":"value","min":0,"max":100,"interval":50,
                                          "axisLabel":{"formatter":"{value}%"}},
                                   series=game_evolution(frames,ply))
            history.update()
    return layout,render


def panel(controller, coordinate):
    with ui.expansion("Live AI Analysis",value=True).classes("gomoku-panel"):
        modes = ui.select({"off":"Off","fixed":"Fixed Budget Analysis","continuous":"Continuous Analysis"},
                          value=controller.mode,label="Analysis Mode").classes("w-full")
        source_preference = ui.select({"reference":"固定參考 · latest S3","playing":"對局引擎 · 有即時資料時"},
                                      value=controller.preference,label="推薦來源").classes("w-full")
        source_preference.bind_visibility_from(modes,"value",lambda mode:mode!="off")
        fixed = ui.select({**{k:timed(k,v) for k,v in FIXED_PRESETS.items()},"Custom":"Custom"},
                          value=next((k for k,v in FIXED_PRESETS.items() if v==controller.fixed),"Custom"),
                          label="Fixed Analysis Budget").classes("w-full")
        custom = ui.number("Custom analysis (s)",value=controller.fixed,min=.1,max=WALL_CAP).classes("w-full")
        continuous = ui.select({k:timed(k,v,unlimited="Until Move / Stop") for k,v in CONTINUOUS_LIMITS.items()},
                               value=next(k for k,v in CONTINUOUS_LIMITS.items() if v==controller.limit),
                               label="Continuous Analysis Limit").classes("w-full")
        fixed.bind_visibility_from(modes,"value",lambda v:v=="fixed")
        custom.bind_visibility_from(modes,"value",lambda v:v=="fixed" and fixed.value=="Custom")
        continuous.bind_visibility_from(modes,"value",lambda v:v=="continuous")
        side_filter = ui.select({"both":"雙方","1":"只看黑方","-1":"只看白方"},value="both",
                                label="棋盤推薦顯示").classes("w-full")
        ui.label(f"Continuous 獨立分析可沿落子重用子樹 · 每局面上限 {SIMULATION_CAP:,} simulations／{WALL_CAP:g} s").classes("gomoku-muted")
        with ui.row():
            def pause():
                with controller.lock:
                    if controller.work:
                        controller.work.pause.set()
                    controller.status = "Paused"
                    controller.halted = True
            def resume():
                with controller.lock:
                    if controller.work:
                        controller.work.pause.clear()
                    elif controller.halted:
                        controller.cancel(clear=True)
                    controller.halted = False
                    controller.status = "Ready"
            def stop():
                with controller.lock:
                    controller.cancel()
                    controller.halted = True
            ui.button("Pause Analysis",on_click=pause).props("flat no-caps")
            ui.button("Resume",on_click=resume).props("flat no-caps")
            ui.button("Stop",on_click=stop).props("flat no-caps")
        info = ui.label().classes("gomoku-budget-text")
        candidates = ui.label().classes("gomoku-analysis-candidates").tooltip(EXPLANATION)
        with ui.expansion("Exact Proof"):
            proof_view = ui.label().classes("gomoku-budget-text")

    def configure(_=None):
        value = custom.value
        custom.set_visibility(modes.value=="fixed" and fixed.value=="Custom")
        if value is not None and .1<=value<=WALL_CAP:
            fixed.options["Custom"] = timed("Custom",value)
            fixed.update()
            controller.configure(modes.value,FIXED_PRESETS.get(fixed.value,value),CONTINUOUS_LIMITS[continuous.value],
                                 preference=source_preference.value)

    for control in (modes, fixed, custom, continuous, source_preference):
        control.on_value_change(configure)
    configure()

    def history_text(frame):
        if not frame:
            return "N/A · 此手沒有歷史分析"
        q = dict(frame.get("q",()))
        visits = dict(frame.get("visits",()))
        suggested = next(iter(frame.get("recommended",())),None)
        actual = frame.get("actual")
        delta = ((q[suggested]-q[actual])/2 if suggested in q and actual in q
                 and min(visits.get(suggested,0),visits.get(actual,0))>=LOW_SUPPORT else None)
        value = f"{delta:+.3f}" if delta is not None else "N/A"
        budget = limits({"seconds":frame.get("limit")},empty="Until Move / Stop")
        strategy = STRATEGIES[frame.get("strategy",POLICY)].label
        return (f'{frame.get("source","Historical analysis")} · {strategy} · Analysis Budget: {budget} · '
                f'{frame.get("elapsed",0):.1f} s · {frame.get("simulations",0):,} simulations · '
                f'{frame.get("proof_source") or "Unknown"} · Expected Score Difference {value}')

    def render(root, work, phase, ready):
        name = "Fixed Analysis" if controller.mode=="fixed" else "Continuous Analysis"
        elapsed = root.elapsed if root and root.complete else perf_counter()-work.started if work else (
            root.elapsed if root else 0.)
        limit = controller.fixed if controller.mode=="fixed" else controller.limit
        if work or root:
            active_limit = work.limit if work else root.limit
            if active_limit != limit:
                name = "Auto Preview"
                limit = active_limit
        playing = root is not None and root.source=="Playing Engine Telemetry"
        if playing:
            limit = root.limit
            name = "Playing Engine Telemetry"
        info.set_text(f"{status(name,elapsed,limit)} · {phase}" + (
            f" · {root.simulations:,} simulations · {root.source}" +
            (f" · 重用子樹（{root.inherited_visits:.1f} 有效舊訪問）" if root.reuse_hit else "") if root else ""))
        if controller.mode=="off":
            info.set_text("Off")
        elif not ready:
            info.set_text("等待第一子，落子後開始分析")
        details = []
        actions = recommendations(root,side_filter.value)
        if root:
            source = ("對局引擎 · 暫定" if not root.complete else "對局引擎 · 最終") if playing else "獨立分析 · 可與對局落子不同"
            heading = f"{STONE_SIDE[root.player]}推薦 · {source}\n{STRATEGIES[root.strategy].label}"
            q, visits = dict(root.q),dict(root.visits)
            for index,action in enumerate(actions,1):
                exact = 1 if index==1 and root.exact==1 else None
                picked = " · 最終落子" if playing and root.complete and action == root.chosen else ""
                if root.opening_only and root.supported_outcome()[0] is None:
                    details.append(f"{index}. {coordinate(action)} · Radius 2 唯一開局候選{picked}")
                    continue
                p = estimate(q.get(action),len(root.position),exact=exact)
                support = visits.get(action,0)
                wdl = f"W {p.win:.1%} / D {p.draw:.1%} / L {p.loss:.1%} · Score {p.score:.3f}" if p else "W/D/L N/A"
                q_label = f"{q[action]:+.3f}" if action in q else "N/A"
                details.append(f"{index}. {coordinate(action)} · {wdl} · Q {q_label} · {support:.3g} visits"
                               + (" · Proven Win" if exact else " · Low Search Support" if support<LOW_SUPPORT else "")
                               + picked)
            if side_filter.value not in ("both",str(root.player)):
                heading = f"{STONE_SIDE[root.player]}推薦已隱藏"
            elif playing and root.complete and root.chosen is not None and root.chosen not in actions:
                details.append(f"最終落子 {coordinate(root.chosen)} · 推薦支持不足")
        else:
            heading = "推薦 N/A"
        candidates.set_text("\n".join((heading,*details)))
        proof_view.set_text(str(asdict(root.proof)) if root and root.proof else
                            str(root.proof_source) if root and root.proof_source else "Unknown")
        return actions
    return render, history_text
