"""Render the conclusions supported by the independently audited tournament."""

from collections import Counter


def duration(seconds):
    h,rest = divmod(round(seconds),3600)
    m,s = divmod(rest,60)
    return f"{h} 小時 {m} 分 {s} 秒"


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def interval(lo,hi,fmt):
    return "—" if lo is None else f"{fmt(lo)}–{fmt(hi)}"


def table(header,rows):
    return ["| "+" | ".join(map(str,row))+" |" for row in (header,["---"]*len(header),*rows)]


def render(path,config,final,counts,rankings,matchups,dev,edges,efficiency,verified):
    plan,arm = config["plan"],config["config"]
    primary = f"new-{arm['checkpoint']}"
    lines = ["# Phase 7D 正式棋力結果","",
             f"凍結配置為 **{primary}／{arm['variant']}／{arm['backend']}**。"
             f"賽程預定 {plan['planned_games']} 局、估計 {duration(plan['estimated_seconds'])}，"
             f"每手 {arm['seconds']:g} 秒，batch {arm['batch']}。","",
             f"**工作配置為 {final['work_strategy']}／{final['variant']}／{final['backend']}。** "
             f"Checkpoint 權重檔 SHA-256 為 {final['sha256']}。"]
    if final["paired_score"] is not None:
        claim = ("新配置跨過預先指定的採用門檻。" if final["evidence_of_gain"] else
                 "本次直接對戰尚未跨過預先指定的採用門檻，因此沿用原版 PV。")
        lines += ["",f"Stochastic 對同權重原版的配對得分為 {pct(final['paired_score'])}，"
                  f"條件 95% 區間為 {interval(*final['conditional_95'],pct)}。{claim}"]
    lines += ["","## 樣本、耗時與驗證",""]
    lines += table(("Cohort","局數","Seed blocks","唯一棋譜","D4 去重","黑勝／和／白勝","對局計時"),
                   [(key,r["games"],r["seed_blocks"],r["unique"],r["d4_unique"],
                     f"{r['outcomes'][1]}／{r['outcomes'][0]}／{r['outcomes'][-1]}",duration(r["seconds"]))
                    for key,r in counts.items()])
    lines += ["",f"正式對局累計 {duration(sum(r['seconds'] for r in counts.values()))}，"
              f"開發對局累計 {duration(sum(r['seconds'] for r in dev))}。"
              f"全部 {verified['independent_replay']} 局完成獨立重播。正式對局共 {verified['plies']} 手，"
              f"{verified['verified_weights']} 個權重檔通過 SHA-256。計時合計排除中斷空檔。","",
              "## 直接對戰","",
              "W／D／L 及得分以左欄策略為視角。區間依交換先後手的 seed block 重抽。"
              "External 只有我方開啟探索，Rapfi 全程原生。",""]
    def wdl(row,prefix=""):
        return "／".join(str(row[prefix+outcome]) for outcome in ("w","d","l"))

    lines += table(("Cohort","左欄","對手","W／D／L","執黑 W／D／L","執白 W／D／L","Blocks","唯一／D4","得分","95% 區間"),
                   [(r["cohort"],r["left"],r["right"],wdl(r),wdl(r,"left_black_"),wdl(r,"left_white_"),
                     r["seed_blocks"],f"{r['distinct']}／{r['d4_unique']}",pct(r["paired_score"]),
                     interval(r["score_lo"],r["score_hi"],pct))
                    for r in matchups if primary in (r["left"],r["right"])])
    conditions = {"DevNative":"雙方原生","DevP0Only":"僅 P0 探索","DevPVOnly":"僅 PV 探索","DevBoth":"雙方探索"}
    lines += ["","## 開局探索診斷","",
              "固定 t31701 的 P0／PV。各臂四局從空盤開始並交換先後手。小樣本用於描述敏感性。",""]
    lines += table(("開發條件","P0 W／D／L","唯一／D4"),
                   [(conditions[r["cohort"]],f"{r['wins']}／{r['draws']}／{r['losses']}",
                     f"{r['unique']}／{r['d4_unique']}") for r in dev if r["cohort"] in conditions])
    focus = {primary,final["baseline"],"rapfi","ddqn-enhanced","ab-inc"}
    lines += ["","## Relative Elo","",
              "三個 cohort 各自以 Enhanced DDQN 1M 定錨。條件式區間保留比較網路及固定初篩邊。"
              "Native 與稀疏配對可能只能給出描述性點估計。未重新評估策略保留 Historical Rating。",""]
    lines += table(("Cohort","策略","Elo","95% 區間","名次區間","分辨狀態","黑方效應","Separation"),
                   [(key,r["strategy"],round(r["elo"]),interval(r["elo_lo"],r["elo_hi"],round),
                     interval(r["rank_lo"],r["rank_hi"],str),r["resolution"],round(r["black_elo"]),
                     "有" if r["separation"] else "無")
                    for key,league in rankings.items() for r in league if r["strategy"] in focus])
    cuts = Counter(r["cohort"] for r in edges if not r["connected"])
    cut = "、".join(f"{key} {n} 邊" for key,n in sorted(cuts.items())) or "0 邊"
    lines += ["",f"移除單一固定邊會失去連通或策略覆蓋的情況為 {cut}。"
              "各榜原始表保留 ridge 敏感度、黑白勝率及排名區間。"
              " [Native Elo](elo_native.csv) · [Stochastic Elo](elo_stochastic.csv) · [External Elo](elo_external.csv)"
              " · [Fixed-edge sensitivity](fixed_edge_sensitivity.csv)","",
              "## 決策成本",""]
    def shown(value,fmt):
        return "—" if value is None else fmt(value)

    lines += table(("Cohort","策略","決策中位數","Simulations 中位數","Nodes 中位數","最大超時","Fallbacks"),
                   [(r["cohort"],r["strategy"],f"{r['decision_median_s']*1000:.1f} ms",
                     shown(r["median_simulations"],round),shown(r["median_nodes"],round),
                     shown(r["max_overrun_s"],lambda x:f"{x*1000:.1f} ms"),r["fallbacks"])
                    for r in efficiency if r["strategy"] in focus|{"latest-tactical"}])
    lines += ["","[全部直接對戰](matchups.csv) · [決策效率](decision_efficiency.csv) · [正式棋譜](formal/games.csv)"
              " · [逐手資料](formal/decisions.csv) · [工作配置](final_selection.json)",""]
    path.write_text("\n".join(lines),encoding="utf-8")
