"""Research data views over published CSV and JSON artifacts."""

from collections import defaultdict
import json
from pathlib import Path

from nicegui import ui

from .research import PHASE, RESULTS, rows
from ...final_integration.registry import DEMO_PRESETS, demo_variant
from .budgets import timed

PHASE_7D = "phase_7d/results/"
CLOSURE = "final_integration/closure/results/"

TIMELINE = (
    ("Phase 1–2","可逆棋盤、棋型與有限預算 Negamax","phase_2/results/search.csv"),
    ("Phase 3","Original／Enhanced DDQN 與樣本效率","phase_3/Final_Report.md"),
    ("Phase 4","UCT 候選、Rollout、局部精確勝防","phase_4c/results/summary.md"),
    ("Phase 5","AlphaZero 訓練、Policy／Value 搜尋消融","phase_5/results/search_effectiveness/summary.md"),
    ("Phase 6","多策略配對與 Neural Alpha-Beta","phase_6/results/comparative/report.md"),
    ("Phase 7–7B","從 DDQN Distillation 到 Hybrid Frozen 評估","phase_7b/results/report.md"),
    ("Phase 7C","空盤 3 秒棋力及 batch 1 瓶頸","phase_7c/Report.md"),
    ("Phase 7D","CUDA Graph、精確證明與外部協定修正","phase_7d/Report.md"),
    ("Final Selection","同權重 S2／S3 的獨立補充實驗","final_integration/closure/README.md"),
)


def data_button(relative, label):
    path = PHASE/relative
    if path.is_file():
        ui.button(label,on_click=lambda:ui.download.file(path)).props("flat no-caps")


def chart(x,y,series):
    return ui.echart({"tooltip":{"trigger":"axis"},"legend":{},
                      "xAxis":{"type":"category","data":x},"yAxis":{"type":"value","name":y},
                      "series":[{"type":"line","name":key,"data":values,"showSymbol":False} for key,values in series.items()]
                     }).classes("w-full").style("height: 340px")


def table(data, fields, *, key):
    return ui.table(columns=[{"name":k,"label":v,"field":k,"align":"left","sortable":True} for k,v in fields],
                    rows=data,row_key=key,pagination=12).classes("w-full")


def document(relative):
    source = PHASE / relative
    return json.loads(source.read_text(encoding="utf-8")) if source.is_file() else {}


def matchup_table(data):
    views = []
    for i, row in enumerate(data):
        def result(prefix=""):
            return "／".join(row[prefix + field] for field in "wdl")
        interval = "–".join(f"{float(row[field]):.1%}" for field in ("score_lo", "score_hi")) if row["score_lo"] else "—"
        views.append(dict(row, id=i, wdl=result(), black=result("left_black_"), white=result("left_white_"),
                          score=f'{float(row["paired_score"]):.1%}', interval=interval))
    table(views, (("left","左欄"), ("right","對手"), ("wdl","勝／和／敗"), ("black","執黑"), ("white","執白"),
                  ("seed_blocks","Seed blocks"), ("distinct","棋譜"), ("d4_unique","D4 去重"),
                  ("score","左欄得分"), ("interval","95% 配對區間")), key="id")


def recent_results():
    work = document(PHASE_7D + "final_selection.json")
    formal = document(PHASE_7D + "formal_config.json").get("config",{})
    if work:
        budget = timed("Phase 7D",formal["seconds"]) if "seconds" in formal else "Phase 7D"
        ui.label(f'{budget} 工作配置 · {work["checkpoint"]} {work["variant"]} · {work["backend"]}')
    ui.label(f'Demo {timed("Standard",DEMO_PRESETS["Standard"])} · latest {demo_variant()} · CUDA Graph')
    groups = rows(PHASE / (PHASE_7D + "matchups.csv"))
    for cohort in ("Native", "Stochastic", "External"):
        with ui.expansion(f"Phase 7D · {cohort}", value=cohort == "Stochastic").classes("w-full"):
            if cohort == "External":
                historical = rows(PHASE / (PHASE_7D + "rapfi_history_status.csv"))
                ui.label(f'Rapfi 250615 採連續對局協定。Phase 7C 有 {len(historical)} 局 indexed BOARD 歷史對戰排除於外部棋力比較。')
                data_button(PHASE_7D + "rapfi.json", "協定與權重稽核")
            matchup_table([row for row in groups if row["cohort"] == cohort])
            data_button(PHASE_7D + f"elo_{cohort.lower()}.csv", "下載個別 cohort Elo")
    selection = document(CLOSURE + "selection.json")
    ui.label("S2／S3 最終補充比較").classes("text-h6")
    if selection:
        interval = selection["s3_95"]
        ci = f'{interval[0]:.1%}–{interval[1]:.1%}' if interval else "未估"
        ui.label(f'S3 得分 {selection["s3_score"]:.1%}（95% {ci}）。採用 {selection["variant"]} · {selection["basis"]}。')
        for cohort in ("Native", "Stochastic"):
            ui.label(cohort)
            matchup_table([row for row in rows(PHASE / (CLOSURE + "matchups.csv")) if row["cohort"] == cohort])
        data_button(CLOSURE + "telemetry.csv", "VCF、Fallback 與 Deadline 記錄")
    else:
        ui.label("補充對戰與證書驗證進行中，沿用已驗證 S2。")


def dashboard():
    with ui.row().classes("items-center justify-between w-full"):
        ui.label("Gomoku 研究結果").classes("text-h4")
        ui.link("開啟互動對局","/experiments/gomoku")
    with ui.tabs().classes("w-full") as tabs:
        rank = ui.tab("正式排行榜")
        latest = ui.tab("Phase 7D 與最終選擇")
        training = ui.tab("學習與搜尋")
        timeline = ui.tab("研究演進")
    with ui.tab_panels(tabs,value=rank).classes("w-full"):
        with ui.tab_panel(rank):
            leaders = rows(RESULTS/"leaderboard.csv")
            matches = rows(RESULTS/"wdl.csv")
            if not leaders:
                ui.label("統一排行榜擷取正式 Tournament 產物。目前正式結果尚未發布。")
            else:
                if not (RESULTS/"evaluation.json").is_file() or '"provisional"' in (RESULTS/"evaluation.json").read_text(encoding="utf-8"):
                    ui.label("目前只有篩選結果，排序仍為 provisional。")
                archived = document("final_integration/results/config.json").get("presets",{})
                cohorts = {k:timed(k,v) for k,v in archived.items() if v is not None}
                selected=ui.select(cohorts,value="Strong",label="歷史時間 cohort").classes("w-full")
                split=ui.select({"all":"全體","color":"黑白","family":"開局類型","opening":"各開局"},
                                value="all",label="WDL 分層").classes("w-full")
                container=ui.column().classes("w-full")

                def render():
                    container.clear()
                    cohort=selected.value
                    top=[r for r in leaders if r["cohort"]==cohort]
                    with container:
                        if not top:
                            ui.label("尚無此 cohort 的結果。")
                            return
                        view=[]
                        for row in top:
                            order = (f"{row['rank_lo']}–{row['rank_hi']}" if row["rank_lo"] and row["rank_lo"]!=row["rank_hi"]
                                     else row["rank_lo"] or "—")
                            band = f"{float(row['lo']):.0f}–{float(row['hi']):.0f}" if row["lo"] else "—"
                            view.append(dict(row,elo=f"{float(row['elo']):.0f}",ci=band,
                                             wdl=f"{row['w']}／{row['d']}／{row['l']}",
                                             ms=f"{float(row['median_ms']):.2f}",
                                             rank=f"{order} · {row['uncertainty']}"))
                        table(view,(("rank","排序與不確定性"),("label","策略／Checkpoint"),("elo","Relative Elo"),
                                    ("ci","95% 區間"),("wdl","勝／和／敗"),("unique_games","不同棋譜"),
                                    ("opening_coverage","開局"),("ms","決策 ms 中位數"),
                                    ("median_nodes","Nodes"),("median_simulations","Simulations")),key="strategy")
                        points=[[float(r["median_ms"]),float(r["elo"]),r["label"]] for r in top]
                        ui.echart({"tooltip":{"formatter":"{c}"},"xAxis":{"type":"log","name":"決策時間 ms"},
                                   "yAxis":{"name":"Relative Elo"},"series":[{"type":"scatter","data":points}]
                                  }).classes("w-full").style("height:320px")
                        filtered=[r for r in matches if r["cohort"]==cohort and r["view"]==split.value]
                        if split.value=="all":
                            names=[r["strategy"] for r in top]
                            pairs={(r["strategy"],r["opponent"]):f"{r['w']}/{r['d']}/{r['l']}" for r in filtered}
                            matrix=[{"name":a,**{b:pairs.get((a,b),"—") for b in names}} for a in names]
                            table(matrix,(("name","主體"),*((b,b) for b in names)),key="name")
                        else:
                            table([dict(r,id=i) for i,r in enumerate(filtered)],
                                  (("strategy","主體"),("opponent","對手"),("label","分層"),("w","勝"),("d","和"),("l","敗")),key="id")
                selected.on_value_change(lambda _:render())
                split.on_value_change(lambda _:render())
                render()
                data_button("final_integration/results/leaderboard.csv","下載 Elo CSV")
                data_button("final_integration/results/decisions.csv","下載逐手資料")
            ui.label("此處保留 Final Integration 各預算的歷史 cohort。新版空盤及有效 Rapfi 證據位於 Phase 7D 分頁。")
        with ui.tab_panel(latest):
            recent_results()
        with ui.tab_panel(training):
            ui.label("DDQN Hybrid").classes("text-h6")
            curve=rows(PHASE/"phase_7b/results/learning_curves.csv")
            x=[f"{float(r['active_hours']):.2f}" for r in curve]
            chart(x,"Loss",{"TD":[float(r["td_loss"]) if r["td_loss"] else None for r in curve],
                            "Policy":[float(r["policy_loss"]) if r["policy_loss"] else None for r in curve]})
            chart(x,"累積資料與更新",{"Transitions":[int(r["transitions"]) for r in curve],
                                    "Gradient updates":[int(r["updates"]) for r in curve]})
            scales=[r for r in rows(PHASE/"phase_7b/results/scaling_summary.csv") if r["scope"]=="all" and r["mode"]=="p0"]
            chart([r["budget"] for r in scales],"比例",{"Top-1":[float(r["accuracy"]) for r in scales],
                  "正解 visit mass":[float(r["mass"]) for r in scales],"Root MSE":[float(r["root_mse"]) for r in scales]})
            table(scales,(("budget","Simulations"),("correct","命中"),("correction","Correction"),
                          ("regression","Regression"),("depth","搜尋深度"),("coverage","Coverage")),key="budget")
            ui.label("固定戰術題早期飽和。更高預算可降低 Root Value Error，最終動作命中不一定提高。")
            ui.label("Phase 7B 的 R2 對照未顯示穩定棋力或單局效率增益。")
            ui.label("正式訓練缺少純 TD 控制組，Policy Distillation 的個別貢獻無法識別。")
            for source,label in (("checkpoint_confirmation.csv","Checkpoint 選擇"),("paired_deltas.csv","Reuse 與預算配對"),
                                 ("latency.csv","搜尋延遲"),("learning_curves.csv","逐輪訓練資料")):
                data_button("phase_7b/results/"+source,label)
            ui.label("Original／Enhanced AlphaZero").classes("text-h6")
            for directory, label in (("formal_4000", "Original"), ("enhanced", "Enhanced")):
                path = PHASE / f"phase_5/results/{directory}/training.jsonl"
                if path.is_file():
                    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
                    ui.label(label)
                    chart([r["games"] for r in entries], "訓練 loss",
                          {"Policy CE": [r.get("policy_loss") for r in entries],
                           "Value MSE": [r.get("value_loss") for r in entries]})
            ui.label("Phase 7D 計算與證明").classes("text-h6")
            backend = rows(PHASE / (PHASE_7D + "backend_summary.csv"))
            table([dict(row, speedup=f'{float(row["speedup"]):.2f}', fixed512_median=f'{float(row["fixed512_median"]):.3f}') for row in backend],
                  (("backend","Backend"), ("eligible","符合一致性"), ("trace_matches","相同軌跡"),
                   ("fixed512_median","512 次秒數中位數"), ("speedup","端到端倍率")), key="backend")
            classical = document(PHASE_7D + "classical_selection.json")
            if classical:
                ui.label(f'Classical Alpha-Beta 增量棋型端到端加速 {classical["speedup"]:.2f}×。')
            verification = document(PHASE_7D + "verification.json")
            if verification:
                ui.label(f'正式證書 {verification["formal_proof_checks"]} 份。正式及開發對局共 {verification["independent_replay"]} 局完成獨立重播。')
            data_button(PHASE_7D + "tactical_runs.csv", "戰術題與證書驗證")
        with ui.tab_panel(timeline):
            for phase,question,source in TIMELINE:
                with ui.card().classes("w-full"):
                    ui.label(phase).classes("text-weight-bold")
                    ui.label(question)
                    data_button(source,"正式研究產物")
            data_button("final_integration/Final_Report.md","最終研究報告")
            data_button("final_integration/Final_Integration.ipynb","整合 Notebook")
