"""Tkinter/ttk desktop sandbox."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event
import tkinter as tk
from tkinter import filedialog, ttk

from ..core.board import Board
from ..phase_2.search import Config
from ..phase_6.policies import DEMO_NAMES
from .session import batch, choose, replay

RUNS = Path(__file__).parent/"demo_runs"


class Sandbox:
    def __init__(self,root):
        self.root=root
        root.title("EXP-004 · Freestyle Gomoku")
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.executor=ThreadPoolExecutor(max_workers=1)
        self.board=Board()
        self.seats={1:tk.StringVar(value="Human"),-1:tk.StringVar(value="Alpha-Beta")}
        self.seed=tk.StringVar(value="404")
        self.nodes=tk.StringVar(value="1000")
        self.games=tk.StringVar(value="3")
        self.model_paths={k:tk.StringVar() for k in ("DDQN","AZ")}
        self.device=tk.StringVar(value="auto")
        self.simulations=tk.StringVar(value="64")
        self.seconds=tk.StringVar(value="1")
        self.full=tk.BooleanVar(value=False)
        self.status=tk.StringVar()
        self.pending=None
        self.cancel=None
        self.auto=False
        self.progress=SimpleQueue()
        self.diagnostics={}
        self.position=(32,32)
        top=ttk.Frame(root,padding=10)
        top.pack(fill="x")
        self.options=[]
        for column,player in enumerate((1,-1)):
            ttk.Label(top,text="Black" if player==1 else "White").grid(row=0,column=column,sticky="w")
            box=ttk.Combobox(top,textvariable=self.seats[player],values=DEMO_NAMES,state="readonly",width=31)
            box.grid(row=1,column=column,padx=(0,6))
            self.options.append((box,"readonly"))
        for column,(name,var) in enumerate((("Seed",self.seed),("Nodes / search",self.nodes),("Batch games",self.games)),2):
            ttk.Label(top,text=name).grid(row=0,column=column,sticky="w")
            box=ttk.Entry(top,textvariable=var,width=12)
            box.grid(row=1,column=column,padx=(0,6))
            self.options.append((box,"normal"))
        mode=ttk.Checkbutton(top,text="Full legal search",variable=self.full)
        mode.grid(row=1,column=5)
        self.options.append((mode,"normal"))
        for row,(label,var) in enumerate(self.model_paths.items(),2):
            ttk.Label(top,text=label+" model").grid(row=row,column=0,sticky="w")
            entry=ttk.Entry(top,textvariable=var,width=43)
            entry.grid(row=row,column=1,columnspan=3,sticky="ew")
            button=ttk.Button(top,text="Browse",command=lambda v=var:self.browse(v))
            button.grid(row=row,column=4)
            self.options.extend([(entry,"normal"),(button,"normal")])
        for col,(label,var) in enumerate((("Device",self.device),("Simulations",self.simulations),("Seconds",self.seconds)),0):
            ttk.Label(top,text=label).grid(row=4,column=col,sticky="w")
            entry=ttk.Entry(top,textvariable=var,width=13)
            entry.grid(row=5,column=col,sticky="w")
            self.options.append((entry,"normal"))
        bar=ttk.Frame(root,padding=(10,2))
        bar.pack(fill="x")
        for title,fn in (("Step",self.step),("Auto",self.start_auto),("Pause",self.pause),
                         ("Reset",self.reset),("Save",self.save),("Load",self.load),("Batch",self.start_batch)):
            ttk.Button(bar,text=title,command=fn,width=8).pack(side="left",padx=2)
        body=ttk.Frame(root,padding=10)
        body.pack(fill="both",expand=True)
        self.canvas=tk.Canvas(body,width=512,height=512,bg="#ddb476",highlightthickness=0)
        self.canvas.pack(side="left")
        self.canvas.bind("<Button-1>",self.click)
        panel=ttk.Frame(body,padding=(12,0,0,0))
        panel.pack(side="left",fill="both",expand=True)
        ttk.Label(panel,text="Search diagnostics").pack(anchor="w")
        self.details=tk.Text(panel,width=38,height=18,wrap="word",state="disabled")
        self.details.pack(fill="both",expand=True)
        ttk.Label(root,textvariable=self.status,padding=8).pack(anchor="w")
        self.render()
        self.poll()

    def render(self):
        canvas=self.canvas
        canvas.delete("all")
        origin,spacing=self.position
        end=origin+14*spacing
        label_offset=19
        for i in range(15):
            x=origin+i*spacing
            canvas.create_line(origin,x,end,x,fill="#674b2b")
            canvas.create_line(x,origin,x,end,fill="#674b2b")
            for edge in (origin-label_offset,end+label_offset):
                canvas.create_text(x,edge,text="ABCDEFGHIJKLMNO"[i],
                                   fill="#3d2b18",tags=("board_coordinate",))
                canvas.create_text(edge,x,text=str(15-i),
                                   fill="#3d2b18",tags=("board_coordinate",))
        center = origin + 7 * spacing
        canvas.create_oval(center-3, center-3, center+3, center+3,
                           fill="#674b2b", outline="", tags=("center_point",))
        candidates=set(self.diagnostics.get("candidates",()))
        for a,p in enumerate(self.board.cells):
            r,c=divmod(a,15)
            x,y=origin+c*spacing,origin+r*spacing
            if p:
                canvas.create_oval(x-12,y-12,x+12,y+12,
                                   fill="#252b2b" if p==1 else "#faf6e8",
                                   outline="#b44c28" if a==self.board.last_move else "#42392e",
                                   width=3 if a==self.board.last_move else 1)
            elif a in candidates:
                canvas.create_oval(x-2,y-2,x+2,y+2,fill="#805835",outline="")
        if self.board.winner is None:
            status = ("Black" if self.board.player==1 else "White")+" to move"
        else:
            status = {1:"Black wins · +1 / −1",0:"Draw · 0 / 0",-1:"White wins · −1 / +1"}[self.board.winner]
        if self.diagnostics.get("exact_tactical_decision"):
            reason = {
                "immediate_win": "Immediate win",
                "unique_defense": "Unique defense",
                "multiple_threats": "Multiple threats · best-effort defense",
            }[self.diagnostics["root_reason"]]
            status += f" · {reason} · no simulations"
        self.status.set(status)
        self.details.configure(state="normal")
        self.details.delete("1.0","end")
        self.details.insert("1.0","\n\n".join(f"{key.replace('_',' ').title()}\n{value}"
            for key,value in self.diagnostics.items() if key!="candidates"))
        self.details.configure(state="disabled")
        for widget,normal in self.options:
            widget.configure(state="disabled" if self.board.history or self.pending else normal)

    def config(self):
        nodes=int(self.nodes.get())
        seed=int(self.seed.get())
        seconds=float(self.seconds.get())
        if nodes<1 or seed<0 or not 0<seconds<float("inf") or int(self.simulations.get())<1:
            raise ValueError("Use positive search budgets and nonnegative seed")
        return Config(nodes=nodes,seconds=seconds,full=self.full.get(),cancelled=Event()),seed

    def browse(self,var):
        path=filedialog.askopenfilename(filetypes=[("Weights-only model","*.model.pt")])
        if path:
            var.set(path)

    def policy_options(self):
        return dict(device=self.device.get(),simulations=int(self.simulations.get()),
                    ddqn_path=self.model_paths["DDQN"].get(),az_path=self.model_paths["AZ"].get())

    def click(self,event):
        if self.pending or self.seats[self.board.player].get()!="Human" or self.board.winner is not None:
            return
        origin,spacing=self.position
        r,c=round((event.y-origin)/spacing),round((event.x-origin)/spacing)
        if 0<=r<15 and 0<=c<15:
            try:
                self.config()
                self.board.make(r*15+c)
            except ValueError as exc:
                self.status.set(str(exc))
                return
            self.diagnostics={}
            self.render()
            if self.auto:
                self.step()

    def step(self):
        if self.pending or self.board.winner is not None:
            return
        policy=self.seats[self.board.player].get()
        if policy=="Human":
            return
        try:
            config,seed=self.config()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.cancel=config.cancelled
        self.pending=("move",self.executor.submit(choose,self.board.snapshot(),policy,config,seed,len(self.board.history),
                                                 **self.policy_options()))
        self.render()
        self.status.set(f"{policy} thinking…")

    def start_auto(self):
        self.auto=True
        self.step()

    def pause(self):
        self.auto=False
        if self.cancel is not None:
            self.cancel.set()

    def reset(self):
        self.pause()
        self.board=Board()
        self.diagnostics={}
        self.render()

    def save(self):
        RUNS.mkdir(exist_ok=True)
        filename=filedialog.asksaveasfilename(initialdir=RUNS,defaultextension=".json",filetypes=[("Game record","*.json")])
        if filename:
            try:
                _,seed=self.config()
                record=dict(schema=1,size=15,seed=seed,moves=[a for a,_,_ in self.board.history])
                Path(filename).write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
                self.status.set("Replay saved")
            except (OSError,ValueError) as exc:
                self.status.set(str(exc))

    def load(self):
        filename=filedialog.askopenfilename(filetypes=[("Game record","*.json")])
        if not filename:
            return
        try:
            record=json.loads(Path(filename).read_text(encoding="utf8"))
            board=replay(record)
        except (OSError,TypeError,ValueError,KeyError) as exc:
            self.status.set(f"Invalid replay: {exc}")
            return
        self.pause()
        self.board=board
        self.seed.set(str(record["seed"]))
        self.diagnostics={}
        self.render()

    def start_batch(self):
        if self.pending:
            return
        seats={p:v.get() for p,v in self.seats.items()}
        try:
            config,seed=self.config()
            count=int(self.games.get())
            if count<1 or "Human" in seats.values():
                raise ValueError("Batch requires a positive game count and two automated players")
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.auto=False
        self.cancel=config.cancelled
        self.pending=("batch",self.executor.submit(batch,seats,config,seed,count,self.progress,**self.policy_options()))
        self.render()
        self.status.set(f"Batch 0 / {count}")

    def poll(self):
        try:
            while True:
                n,totals=self.progress.get_nowait()
                self.status.set(f"Batch {n} completed · {totals}")
        except Empty:
            pass
        if self.pending and self.pending[1].done():
            kind,job=self.pending
            cancelled=self.cancel.is_set()
            self.pending=self.cancel=None
            try:
                result=job.result()
                if kind=="move" and not cancelled:
                    self.board.make(result.action)
                    self.diagnostics=result.diagnostics
                self.render()
                if kind=="batch":
                    self.status.set(f"{'Batch paused' if cancelled else 'Batch done'} · {result}")
                elif self.auto and not cancelled:
                    self.step()
            except (ValueError,TypeError,RuntimeError) as exc:
                self.auto=False
                self.render()
                self.status.set(str(exc))
        self.root.after(35,self.poll)

    def close(self):
        self.pause()
        self.executor.shutdown(wait=False,cancel_futures=True)
        self.root.destroy()


def main():
    root=tk.Tk()
    Sandbox(root)
    root.mainloop()


if __name__=="__main__":
    main()
