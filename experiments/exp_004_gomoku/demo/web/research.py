"""Read-only analysis and isolated continuation experiments for the Portal."""

import asyncio
from collections import Counter
import json
from math import sqrt
from threading import Event
from time import perf_counter

from nicegui import background_tasks, ui
import numpy as np

from ...final_integration.registry import Budget, DEMO_PRESETS, SOURCE as PHASE, STRATEGIES
from ..session import replay
from .game import ALIAS, Job, calculate, calculate_continuation
from .budgets import limits, status as budget_status, timed

RESULTS = PHASE / "final_integration" / "results"
OPTIONS = {name:strategy.label for name,strategy in STRATEGIES.items()}
LAYERS = {"native_q_values":"DDQN 原生 Q","q_values":"決策 Q（依策略）","native_prior":"完整合法 Neural Prior",
          "probabilities":"根候選 Prior／規則分布",
          "visits":"Visit Counts","visit_distribution":"Visit Distribution",
          "fresh_visits":"Fresh Visits","inherited_distribution":"Inherited Effective Visits"}


def rows(path):
    from csv import DictReader

    if not path.is_file():
        return []
    with path.open(encoding="utf-8",newline="") as stream:
        return list(DictReader(stream))


def rating_for(policy,budget):
    key = ALIAS.get(policy,policy)
    if key not in STRATEGIES or budget.noise or budget.sample_visits or budget.epsilon or budget.prior_temperature != .2:
        return "Unrated"
    if budget.simulations is not None or budget.nodes is not None or budget.depth is not None:
        return "Unrated"
    saved = RESULTS/"config.json"
    if not saved.is_file() or budget.seconds is None:
        return "Unrated"
    historical = json.loads(saved.read_text(encoding="utf-8"))["presets"]
    cohort = next((name for name,seconds in historical.items() if seconds==budget.seconds),None)
    for row in rows(RESULTS/"leaderboard.csv"):
        if row["cohort"] == cohort and row["strategy"] == key:
            interval = f" [{float(row['lo']):.0f}, {float(row['hi']):.0f}]" if row["lo"] else ""
            return f"{timed(cohort,historical[cohort])} · {float(row['elo']):.0f}{interval}"
    return "Unrated"


def board_values(detail, layer):
    d = detail.diagnostics
    values = d.get("visits",{}) if layer == "visit_distribution" else d.get(layer,{})
    scale = sum(values.values()) if layer == "visit_distribution" else 1
    return {int(a):float(v)/scale for a,v in values.items()} if scale else {}


def summary(detail, coordinate, state=None):
    d = detail.diagnostics
    out = {"建議":coordinate(detail.action)}
    if state is not None:
        out["完整合法動作數"] = len(state.legal_actions())
    if "strategy" in d:
        out["Strategy"] = d["strategy"]
        strategy = STRATEGIES.get(d["strategy"]["id"])
        out["Budget"] = "No Search" if strategy and not strategy.searches else limits(d["strategy"]["budget"])
    fields = {"candidates":"候選", "pv":"Principal Variation", "root_reason":"直接勝防原因",
              "exact_value":"Exact Tactical Value", "root_exact_value":"Exact Tactical Value",
              "root_value":"Root Search Value（含未知葉估值）", "evaluation":"當前玩家估值（依策略）",
              "native_value":"Neural Value（當前玩家）",
              "root_coverage":"Coverage","simulations":"Simulations","nodes":"Nodes",
              "inference_calls":"Neural Evaluations","wall_seconds":"Wall Time (s)","fallback":"Fallback",
              "completed_depth":"Alpha-Beta depth", "inherited_fraction":"歷史權重占比", "reuse_hit":"Reuse Hit",
              "fresh_action":"Fresh-only action"}
    for key,label in fields.items():
        value = d.get(key)
        if value is not None:
            if key in {"pv","candidates"}:
                value = " ".join(map(coordinate,value))
            if key == "fresh_action":
                value = coordinate(value)
            out[label] = round(value,5) if isinstance(value,float) else value
    if "tree_depth_distribution" in d:
        out["MCTS Max Depth"] = max(d["tree_depth_distribution"],default=0)
    def points(name):
        values = d.get(name) or {}
        return {coordinate(int(a)):round(float(v),6) for a,v in values.items()} or "N/A"

    def proof_tree(node):
        return {"current_player_value":node["value"],"rule":node["source"],
                "children":{coordinate(a):proof_tree(p) for a,p in node["children"]}}

    architecture = d.get("strategy", {}).get("architecture") or ""
    out["Neural Evaluation"] = {
        "Legal Q-values":points("native_q_values" if "native_q_values" in d else "q_values")
        if ("native_q_values" in d or "ddqn" in architecture and "visits" not in d) else "N/A",
        "Neural Prior":points("native_prior" if "native_prior" in d else "probabilities")
        if ("native_prior" in d or "az" in architecture and "visits" not in d) else "N/A",
        "Neural Value":d.get("native_value",d.get("evaluation","N/A")
                             if d.get("strategy", {}).get("search_version") == "az-raw" else "N/A"),
    }
    out["Search Evaluation"] = {
        "Visit Counts":points("visits"),"Search Q":points("q_values") if "visits" in d else "N/A",
        "Root Prior":points("probabilities") if "visits" in d else "N/A",
        "Principal Variation":out.pop("Principal Variation","N/A"),
        "Depth":out.pop("MCTS Max Depth",out.pop("Alpha-Beta depth","N/A")),
        "Simulations":out.pop("Simulations","N/A"),"Nodes":out.pop("Nodes","N/A"),
        "Neural Evaluations":out.pop("Neural Evaluations","N/A"),
        "Wall Time (s)":out.pop("Wall Time (s)","N/A"),"Search Time (s)":d.get("search_seconds","N/A"),
        "Stop":d.get("stop_reason","N/A"),
        "Backend":d.get("backend",d.get("strategy",{}).get("backend","N/A")),
        "Early stop":d.get("early_stop","N/A"),
    }
    proof = d.get("proof")
    out["Exact Proof"] = {"Status":d.get("proof_status","N/A"),
                          "Source":d.get("proof_source") or "N/A",
                          "Verified certificate":proof_tree(proof) if proof else "N/A",
                          "Scope":"棋譜當前玩家；forced 唯一防守，complete 涵蓋合法子集合。"
                          if proof else "N/A",
                          "Root VCF":d.get("vcf_enabled","N/A"),
                          "VCF result":("Proven Win" if d.get("proof_source")=="vcf" else "Unknown")
                          if d.get("vcf") else "N/A",
                          "VCF seconds":d.get("vcf",{}).get("seconds","N/A")}
    return out


def fixed_cases():
    cases = json.loads((PHASE/"phase_7b/results/setup.json").read_text(encoding="utf-8"))["cases"]
    source = PHASE/"phase_7d/results/tactical_cases.json"
    if source.is_file():
        cases.update(json.loads(source.read_text(encoding="utf-8"))["additional"])
    return cases


def regressions():
    return {r["case_id"] for r in rows(PHASE/"phase_7b/results/scaling.csv")
            if r["goal"]=="forced_win" and r["horizon"]=="5" and r["raw_correct"]=="1" and r["correct"]=="0"}


def continuation_summary(games):
    from ...final_integration.ratings import deduplicate

    count = Counter(r["winner"] for r in games)
    groups = {}
    for row,cluster in deduplicate(games):
        groups.setdefault(cluster,[]).append(row["winner"])
    stats = [(sum(v==1 for v in x)/len(x),sum(v==-1 for v in x)/len(x)) for x in groups.values()]
    intervals = None
    if len(stats) >= 2 and len(set(stats)) > 1:
        rng = np.random.default_rng(725910)
        sample = np.asarray(stats)[rng.integers(len(stats),size=(3000,len(stats)))].mean(axis=1)
        intervals = np.quantile(sample,[.025,.975],axis=0).T.tolist()
    elif len(stats) == len(games) and len(games) > 1:
        n = len(games)
        p = count[1]/n
        center = (p+1.96**2/(2*n))/(1+1.96**2/n)
        half = 1.96*sqrt(p*(1-p)/n+1.96**2/(4*n*n))/(1+1.96**2/n)
        intervals = [[max(0.,center-half),min(1.,center+half)],None]
    return dict(black=count[1],draw=count[0],white=count[-1],games=len(games),
                win_rates=[count[k]/len(games) for k in (1,0,-1)] if games else [],
                independent_clusters=len(groups),unique_games=len({r["trajectory"] for r in games}),intervals=intervals)


def analysis_panel(game, access, worker, store, device, coordinate, draw_map):
    runs = {}
    with ui.expansion("局面比較／戰術棋例",icon="query_stats").classes("gomoku-panel"):
        left = ui.select(OPTIONS,value="latest-s2" if device=="cuda" else "latest-tactical",label="策略 A").classes("w-full")
        right = ui.select(OPTIONS,value="latest-s3" if device=="cuda" else "ab-inc",label="策略 B").classes("w-full")
        timing = ui.select({"fixed":"固定搜尋量","timed":"固定時間"},value="fixed",label="比較預算").classes("w-full")
        simulations = ui.select({n:f"{n:,} simulations / {n:,} nodes" for n in (128,512,1024,2048,4096)},
                                value=512,label="Position Analysis · work cap").classes("w-full")
        times = {v:timed(k,v) for k,v in DEMO_PRESETS.items() if v is not None}
        seconds = ui.select(times,value=DEMO_PRESETS["Standard"],label="Position Analysis · time").classes("w-full")
        simulations.bind_visibility_from(timing,"value",lambda v:v=="fixed")
        seconds.bind_visibility_from(timing,"value",lambda v:v=="timed")
        cases = fixed_cases()
        case_options = {"current":"目前棋局",**{k:f"{k} · {v['goal']}" for k,v in cases.items()}}
        case_options.update({k:case_options[k]+" · 5-ply Search Regression" for k in regressions()})
        selected = ui.select(case_options,value="current",label="局面",with_input=True).classes("w-full")
        layer = ui.select(LAYERS,value="visits",label="圖層").classes("w-full")
        side = ui.select(["A","B"],value="B",label="圖層來源").classes("w-full")
        status = ui.label()
        timing_label = ui.label().classes("gomoku-budget-text")
        result = ui.column().classes("w-full")
        stop = Event()
        current = None

        def clock():
            if current:
                budget, began = current
                label = budget_status("Position Analysis",perf_counter()-began,budget.seconds)
                timing_label.set_text(label if budget.seconds is not None else f"{label} · {limits(vars(budget))}")
        ui.timer(.5,clock)

        def redraw():
            if runs:
                draw_map(runs["state"],board_values(runs[side.value],layer.value))
        layer.on_value_change(lambda _:redraw())
        side.on_value_change(lambda _:redraw())
        ui.button("停止比較",on_click=stop.set).props("flat")

        async def analyse():
            nonlocal current
            if not access():
                return
            stop.clear()
            view = game.view()
            case = cases.get(selected.value)
            moves = tuple(case["moves"]) if case else game.trajectory()
            state = replay(dict(schema=1,size=15,seed=view.settings.seed,moves=list(moves))).snapshot()
            if state.winner is not None:
                status.set_text("終局沒有可搜尋的合法決策。")
                return
            policies = (left.value,right.value)
            budget = (Budget(simulations=int(simulations.value),nodes=int(simulations.value))
                      if timing.value=="fixed" else Budget(seconds=float(seconds.value)))
            state_ply = sum(x!=0 for x in state.cells)
            status.set_text("比較中")
            async with worker:
                try:
                    with store.computing():
                        picked = []
                        for policy in policies:
                            if stop.is_set() or not access():
                                return
                            job = Job(0,0,state,policy,view.settings.seed,state_ply,stop,budget,analysis=True,moves=moves)
                            current = (budget,perf_counter())
                            picked.append(await asyncio.to_thread(calculate,job,device))
                except Exception as exc:
                    status.set_text(str(exc))
                    return
                finally:
                    clock()
                    current = None
            if stop.is_set() or not access():
                return
            runs.update({"state":state,"A":picked[0],"B":picked[1]})
            result.clear()
            with result:
                targets = set(case["correct"]) if case else set()
                if case:
                    value = case.get("proof_value")
                    witness = case.get("witness")
                    if targets:
                        ui.label("已證明正解 · " + ", ".join(map(coordinate,sorted(targets))))
                    elif witness:
                        ui.label(f'獨立驗證的證書 · Value {witness["value"]:+g} · 正解動作集合尚未完整標記')
                        with ui.expansion("棋例參考證書"):
                            ui.code(json.dumps(witness,ensure_ascii=False,indent=2),"json")
                    else:
                        ui.label(f"Exact Value {value:+g}" if value is not None else "Unknown · 無已證明標籤")
                for key,pick,policy in zip(("A","B"),picked,policies,strict=True):
                    ui.label(f"{key} · {OPTIONS[policy]}").classes("text-weight-bold")
                    detail = summary(pick,coordinate,state)
                    if targets:
                        layer_values = (board_values(pick,"visit_distribution") or board_values(pick,"probabilities")
                                        or board_values(pick,"native_prior"))
                        detail["命中"] = pick.action in targets
                        if layer_values:
                            detail["正解機率質量"] = round(sum(layer_values.get(a,0.) for a in targets),5)
                    ui.code(json.dumps(detail,ensure_ascii=False,indent=2),language="json").classes("w-full")
                if targets:
                    delta = "Correction" if picked[0].action not in targets and picked[1].action in targets else (
                        "Regression" if picked[0].action in targets and picked[1].action not in targets else "命中狀態一致")
                    ui.label(delta)
            redraw()
            status.set_text("完成。研究標籤獨立於策略呼叫。")

        async def start():
            button.disable()
            try:
                await asyncio.shield(background_tasks.create(analyse()))
            finally:
                if access():
                    button.enable()
        button=ui.button("比較此局面",on_click=start)
    return stop


def continuation_panel(game, access, worker, store, device):
    stop = Event()
    saved = []
    with ui.expansion("續演勝率／配對模擬",icon="science").classes("gomoku-panel"):
        black = ui.select(OPTIONS,value="latest-tactical",label="黑方續演策略").classes("w-full")
        white = ui.select(OPTIONS,value="tactical",label="白方續演策略").classes("w-full")
        rivals = ui.select(OPTIONS,value=[],multiple=True,label="額外配對對手").classes("w-full")
        openings = {"current":None}
        settings_file = RESULTS/"config.json"
        if settings_file.is_file():
            for row in json.loads(settings_file.read_text(encoding="utf-8"))["openings"][:4]:
                openings[row["name"]]=row["moves"]
        start_position = ui.select(list(openings),value="current",label="共同起始棋面").classes("w-full")
        seeds = ui.number("續演 seed",value=410,min=0,max=2**32-1,precision=0).classes("w-full")
        count = ui.number("Replications",value=4,min=1,max=24,precision=0).classes("w-full")
        budget = ui.select({n:f"{n:,} simulations / {n:,} nodes" for n in (64,128,512,1024)},
                           value=128,label="Continuation · work cap per move").classes("w-full")
        time_choices = {k:DEMO_PRESETS[k] for k in ("Fast","Standard","Strong")}
        seconds = ui.select({"fixed":"Fixed simulations / nodes",**{k:timed(k,v) for k,v in time_choices.items()}},
                            value="fixed",label="Continuation Budget").classes("w-full")
        epsilon = ui.number("Raw DDQN ε",value=0,min=0,max=1,step=.05).classes("w-full")
        swap = ui.checkbox("共同棋面與 seed 交換黑白")
        progress = ui.label()
        timing_label = ui.label().classes("gomoku-budget-text")
        current = None

        def new_turn(policy,budget,began):
            nonlocal current
            current = policy,budget,began

        def clock():
            if current:
                policy,budget,began = current
                seconds = budget.seconds if STRATEGIES[policy].searches else None
                elapsed = budget_status("Continuation",perf_counter()-began,seconds)
                label = limits(vars(budget)) if STRATEGIES[policy].searches else "No Search"
                timing_label.set_text(f"{elapsed} · {OPTIONS[policy]} · {label}")
        ui.timer(.5,clock)
        matrix = ui.column().classes("w-full")
        def cancel():
            stop.set()
            progress.set_text(f"正在取消。已保留 {len(saved)} 份完整對局。")
        ui.button("取消續演",on_click=cancel).props("flat")
        export = ui.button("下載續演棋譜",on_click=lambda:ui.download.content(
            json.dumps(saved),"continuations.json") if access() else None)
        export.disable()

        async def simulate():
            nonlocal current
            stop.clear()
            saved.clear()
            export.disable()
            limit=time_choices.get(seconds.value)
            cfg = Budget(seconds=limit,simulations=int(budget.value) if limit is None else None,
                         nodes=int(budget.value) if limit is None else None,epsilon=float(epsilon.value))
            pairs = [(black.value,opponent) for opponent in dict.fromkeys([white.value,*rivals.value])][:6]
            repetitions = max(1,min(24,int(count.value)))
            seed = int(seeds.value)
            prefix = list(game.trajectory()) if start_position.value=="current" else openings[start_position.value]
            swap_seats = swap.value
            if replay(dict(schema=1,size=15,seed=seed,moves=prefix)).winner is not None:
                progress.set_text("請選擇未終局的棋面。")
                return
            total = repetitions*len(pairs)*(2 if swap_seats else 1)
            if total>72:
                progress.set_text("請將局數調整至 72 局以內。")
                return
            matrix.clear()
            try:
                for i in range(repetitions):
                    arms = [arm for p in pairs for arm in ((p,p[::-1]) if swap_seats else (p,))]
                    for pair in arms:
                        if stop.is_set() or not access():
                            return
                        opening=dict(name=start_position.value,family="Interactive",moves=prefix,seed=seed+i)
                        async with worker:
                            with store.computing():
                                game_row = await asyncio.to_thread(calculate_continuation,*pair,opening,(cfg,cfg),
                                                                   device,stop,new_turn)
                        if stop.is_set() or not access():
                            return
                        saved.append(game_row)
                        s = continuation_summary(saved)
                        progress.set_text(f"{len(saved)}/{total} · 黑／和／白 "
                                          f"{s['black']}／{s['draw']}／{s['white']} · {s['unique_games']} 份不同棋譜 "
                                          f"· {s['independent_clusters']} 叢集 · 黑勝 {s['win_rates'][0]:.1%} "
                                          f"白勝 {s['win_rates'][2]:.1%} · 95% {s['intervals'] or '未估'}")
                        export.enable()
                matrix_rows=[]
                for a,b in pairs:
                    selected=[r for r in saved if (r["black"],r["white"]) in {(a,b),(b,a)}]
                    scores=Counter(r["winner"]*(1 if r["black"]==a else -1) for r in selected)
                    decisions=[d["seconds"] for r in selected for d in r["decisions"] if d["policy"]==a]
                    matrix_rows.append(dict(opponent=OPTIONS[b],wdl=f"{scores[1]}／{scores[0]}／{scores[-1]}",
                                            unique=len({r["trajectory"] for r in selected}),
                                            ms=float(np.median(decisions)*1000) if decisions else None))
                with matrix:
                    ui.table(columns=[dict(name=k,label=title,field=k) for k,title in (
                        ("opponent","對手"),("wdl","勝／和／敗"),("unique","不同棋譜"),("ms","主策略中位 ms"))],
                        rows=matrix_rows,row_key="opponent").classes("w-full")
            except InterruptedError:
                progress.set_text(f"已取消。保留 {len(saved)} 份完整對局。")
            except Exception as exc:
                progress.set_text(str(exc))
            finally:
                clock()
                current = None

        async def start():
            button.disable()
            try:
                await asyncio.shield(background_tasks.create(simulate()))
            finally:
                if access():
                    button.enable()
        button=ui.button("開始背景續演",on_click=start)
        ui.label("勝率只適用於所選棋面、雙方策略、seed 與預算。棋譜與排行榜分開。").classes("gomoku-muted")
    return stop
