"""Local desktop app: a small dashboard on 127.0.0.1 (random per-launch token), opened in a native window
(pywebview, if installed) or your browser. Read-only except a kill-switch button (the safe direction).
Approving live orders / authorizing modes / resetting kill switches stay in the CLI/admin API on purpose."""
from __future__ import annotations

import secrets
import threading
import json

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>TradeAI</title>
<style>:root{color-scheme:light dark}body{font:15px system-ui;margin:0;padding:16px;max-width:760px;margin:auto}
h1{font-size:20px}.card{border:1px solid #8884;border-radius:10px;padding:12px;margin:10px 0}pre{white-space:pre-wrap;font-size:12px;margin:0}
button{padding:8px 14px;border-radius:8px;border:1px solid #c33;background:#c33;color:#fff;font-weight:600}.m{display:inline-block;padding:2px 8px;border-radius:99px;background:#8883}</style>
<h1>TradeAI <span class=m id=mode>…</span></h1>
<div class=card><b>Account</b><pre id=acct></pre></div><div class=card><b>Risk</b><pre id=risk></pre></div>
<div class=card><b>Journal</b><pre id=jr></pre></div><div class=card><b>Alerts</b><pre id=al></pre></div>
<button onclick="kill()">KILL SWITCH (stop all trading)</button>
<script>const T=new URLSearchParams(location.search).get('t'),H={headers:{'x-token':T}};
async function g(p){const r=await fetch(p,H);return r.json()}
async function load(){const s=await g('/api/state');mode.textContent=s.mode;acct.textContent=JSON.stringify(s.account,null,1);
risk.textContent=JSON.stringify(s.risk,null,1);jr.textContent=JSON.stringify(s.journal,null,1);al.textContent=JSON.stringify(s.alerts,null,1)}
async function kill(){if(confirm('Halt all trading?')){await fetch('/api/kill',{method:'POST',...H});load()}}
load();setInterval(load,15000)</script>"""


def create_ui(ctx, token: str):
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import HTMLResponse

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def auth(t):
        if not secrets.compare_digest(t or "", token):
            raise HTTPException(401)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @app.get("/api/state")
    def state(x_token: str = Header(None)):
        auth(x_token)
        return dashboard_state(ctx)

    @app.post("/api/kill")
    def kill(x_token: str = Header(None)):
        auth(x_token)
        for sc in ("paper", "paper_rules", "live"):
            ctx.risk.trigger_kill(sc, "manual kill from app")
        return {"ok": True}

    return app


def dashboard_state(ctx):
    c = ctx.tools.call
    try:
        alerts = ctx.alerts.check_system()
    except Exception as e:
        alerts = {"error": str(e)[:100]}
    return {"mode": ctx.modes.current().value, "account": c("account_status"), "risk": c("risk_status"),
            "journal": c("journal_summary"), "alerts": alerts}


def _run_tk_app(ctx):
    """Native workspace for research, paper execution and learning."""
    import os, queue, threading
    from dataclasses import replace
    import tkinter as tk
    from tkinter import messagebox, ttk
    from .ai.agent import ResearchAgent, TradingAgent
    from .ai.llm import make_client
    from .strategies import BUILTINS

    bg, panel, fg, muted = "#0b1020", "#121a2b", "#edf2ff", "#9aa9c4"
    root=tk.Tk(); root.title("TradeAI | AI Trading Research"); root.geometry("1180x820"); root.minsize(900,650); root.configure(bg=bg)
    st=ttk.Style(root)
    try: st.theme_use("clam")
    except tk.TclError: pass
    st.configure("TFrame",background=bg); st.configure("TLabel",background=bg,foreground=fg,font=("Segoe UI",10))
    st.configure("Muted.TLabel",background=bg,foreground=muted,font=("Segoe UI",9))
    st.configure("Title.TLabel",background=bg,foreground=fg,font=("Segoe UI",23,"bold"))
    st.configure("Card.TLabelframe",background=panel,foreground=fg,bordercolor="#26334b")
    st.configure("Card.TLabelframe.Label",background=panel,foreground=fg,font=("Segoe UI",10,"bold"))
    st.configure("TButton",padding=(10,7),font=("Segoe UI",9,"bold")); st.configure("Accent.TButton",background="#315da8",foreground="white")
    st.configure("Stop.TButton",background="#6f2938",foreground="white"); st.configure("TNotebook",background=bg,borderwidth=0)
    st.configure("TNotebook.Tab",background=panel,foreground=muted,padding=(15,9),font=("Segoe UI",9,"bold"))
    st.map("TNotebook.Tab",background=[("selected","#182338")],foreground=[("selected",fg)])
    st.configure("TEntry",fieldbackground="#0e1626",foreground=fg,insertcolor=fg,padding=7)
    st.configure("TCombobox",fieldbackground="#0e1626",foreground=fg,padding=6)
    outer=ttk.Frame(root,padding=18); outer.pack(fill="both",expand=True)
    head=ttk.Frame(outer); head.pack(fill="x",pady=(0,12)); ttk.Label(head,text="TradeAI",style="Title.TLabel").pack(side="left")
    badge=tk.Label(head,text="PAPER MODE",bg="#15392f",fg="#62d6a6",padx=14,pady=8,font=("Segoe UI",9,"bold")); badge.pack(side="right")
    ttk.Label(outer,text="Research · validation · paper trading · learning journal",style="Muted.TLabel").pack(anchor="w",pady=(0,12))
    tabs=ttk.Notebook(outer); tabs.pack(fill="both",expand=True); pages={}
    for key,title in (("home","Overview"),("research","Research Lab"),("runner","Paper Agent"),("learning","Learning & Trades"),("connect","Connections")):
        p=ttk.Frame(tabs,padding=15); tabs.add(p,text=title); pages[key]=p
    tabs.select(pages["home"])
    status=tk.StringVar(value="Ready · paper mode · real trading disabled")
    ttk.Label(outer,textvariable=status,style="Muted.TLabel").pack(anchor="w",pady=(9,0))
    jobs,busy,auto=queue.Queue(),False,False
    def box(parent,height=20):
        f=ttk.Frame(parent); t=tk.Text(f,wrap="word",height=height,relief="flat",bd=0,padx=12,pady=10,bg="#0e1626",fg=fg,insertbackground=fg,font=("Consolas",9),state="disabled")
        sb=ttk.Scrollbar(f,orient="vertical",command=t.yview); t.configure(yscrollcommand=sb.set); t.pack(side="left",fill="both",expand=True); sb.pack(side="right",fill="y"); return f,t
    def put(t,v):
        t.configure(state="normal"); t.delete("1.0","end"); t.insert("1.0",v if isinstance(v,str) else json.dumps(v,indent=2,ensure_ascii=False,default=str)); t.configure(state="disabled")
    def work(label,fn,done=None):
        nonlocal busy
        if busy: status.set("Another task is running; wait for it to finish."); return
        busy=True; status.set(label+"…")
        def run():
            try: jobs.put((True,fn(),done))
            except Exception as e: jobs.put((False,f"{type(e).__name__}: {e}",done))
        threading.Thread(target=run,daemon=True).start()
    def pump():
        nonlocal busy
        try:
            while True:
                ok,val,done=jobs.get_nowait(); busy=False
                if done: done(ok,val)
                status.set("Finished" if ok else "Error · "+str(val))
        except queue.Empty: pass
        root.after(120,pump)

    # Overview
    home=pages["home"]; row=ttk.Frame(home); row.pack(fill="x",pady=(0,12)); metrics={}
    for i,(k,label) in enumerate((("equity","PAPER EQUITY"),("positions","OPEN POSITIONS"),("deployed","VALIDATED STRATEGIES"),("tokens","AI TOKENS TODAY"))):
        c=tk.Frame(row,bg=panel,padx=14,pady=12); c.grid(row=0,column=i,sticky="nsew",padx=(0 if i==0 else 8,0)); row.columnconfigure(i,weight=1)
        tk.Label(c,text=label,bg=panel,fg=muted,font=("Segoe UI",8,"bold")).pack(anchor="w")
        metrics[k]=tk.Label(c,text="—",bg=panel,fg=fg,font=("Segoe UI",18,"bold")); metrics[k].pack(anchor="w",pady=(6,0))
    hw,ht=box(home,22); hw.pack(fill="both",expand=True)
    def refresh_home():
        def load():
            routed=bool(getattr(ctx,"route_to_testnet",False) and getattr(ctx,"testnet",None) is not None)
            account=ctx.testnet.account({}) if routed else ctx.tools.call("account_status")
            if routed:
                account={**account,"mode":"testnet","risk":ctx.risk.status("testnet",account["equity"])}
            scope="testnet" if routed else "paper"
            return {"account":account,"risk":ctx.risk.status(scope,account.get("equity",account.get("paper_equity"))),
                    "performance":ctx.tools.call("performance",{"mode":scope}),
                    "strategies":ctx.tools.call("list_strategies"),"experiments":ctx.db.recent_experiments(12),
                    "tokens_today":ctx.db.tokens_today(),"scope":scope}
        def done(ok,d):
            if not ok: put(ht,d); return
            a=d["account"]; eq=a.get("equity",a.get("paper_equity",0)); metrics["equity"].configure(text="USD {:,.2f}".format(eq))
            metrics["positions"].configure(text=str(len(a.get("positions",[])))); metrics["deployed"].configure(text=str(len(d["strategies"].get("deployed",[]))))
            metrics["tokens"].configure(text=str(d["tokens_today"]))
            badge.configure(text="BINANCE SPOT TESTNET" if getattr(ctx,"route_to_testnet",False) else a.get("mode","paper").upper()+" MODE")
            val=d["performance"].get("validated",{}); exp=d["performance"].get("exploratory",{})
            deployed=d["strategies"].get("deployed",[])
            lines=["ACCOUNT",f"Mode: {a.get('mode','paper')}  |  Equity: USD {eq:,.2f}",
                   f"Open positions: {len(a.get('positions',[]))}  |  {d['scope'].title()} kill switch: {'ON' if a.get('risk',{}).get('killed') else 'off'}",
                   "", "RESULTS",f"Validated trades: {val.get('n',0)}  |  Total P/L: {val.get('total_pnl',0)}",
                   f"Exploratory trades: {exp.get('n',0)}  |  kept separate from validated results",
                   "", "DEPLOYED STRATEGIES"]
            lines += [f"• {x['strategy']} · {x['symbol']} · {x['tf']}" for x in deployed] or ["None yet. Run walk-forward validation in Research Lab; only passing strategies are deployed."]
            lines += ["", "RECENT EXPERIMENTS"]+[f"#{x['id']} {x['strategy']} · {x['symbol']} · {x['verdict']}" for x in d["experiments"]]
            put(ht,"\n".join(lines))
        work("Refreshing overview",load,done)

    # Research
    rp=pages["research"]; form=ttk.LabelFrame(rp,text="Market and strategy",style="Card.TLabelframe",padding=12); form.pack(fill="x",pady=(0,10))
    strategy=tk.StringVar(value=next(iter(BUILTINS))); symbol=tk.StringVar(value=ctx.settings.symbols[0]); tf=tk.StringVar(value=ctx.settings.timeframe); source=tk.StringVar(value="auto")
    for i,(label,var,vals,width) in enumerate((("Strategy",strategy,tuple(BUILTINS),22),("Symbol",symbol,(),18),("Timeframe",tf,("5m","15m","30m","1h","4h","1d","1w"),10),("Data source",source,("auto","ccxt:binance","yfinance","synthetic","local"),16))):
        ttk.Label(form,text=label,style="Muted.TLabel").grid(row=0,column=i,sticky="w",padx=(0,8))
        ttk.Combobox(form,textvariable=var,values=vals,width=width,state="normal" if label=="Symbol" else "readonly").grid(row=1,column=i,sticky="ew",padx=(0,8),pady=(4,0)); form.columnconfigure(i,weight=1)
    acts=ttk.Frame(rp); acts.pack(fill="x",pady=(0,9)); rw,rt=box(rp,18); rw.pack(fill="both",expand=True)
    def research(tool,label):
        args={"symbol":symbol.get().strip(),"timeframe":tf.get(),"source":None if source.get()=="auto" else source.get()}
        if tool != "load_data": args["strategy"]=strategy.get()
        if not args["symbol"]: messagebox.showinfo("Symbol required","Enter a symbol such as BTC/USDT or AAPL.",parent=root); return
        work(label,lambda:ctx.tools.call(tool,args),lambda ok,v:put(rt,v))
    ttk.Button(acts,text="Fetch data",command=lambda:research("load_data","Fetching market data")).pack(side="left",padx=(0,7))
    ttk.Button(acts,text="Quick backtest",command=lambda:research("backtest","Running backtest")).pack(side="left",padx=(0,7))
    ttk.Button(acts,text="Walk-forward validate + deploy",style="Accent.TButton",command=lambda:research("validate","Running full validation")).pack(side="left")
    goal=ttk.LabelFrame(rp,text="AI research request · uses connected model and token budget",style="Card.TLabelframe",padding=9); goal.pack(fill="x",pady=(9,0))
    goalvar=tk.StringVar(value="Compare strategies and report only robust out-of-sample evidence.")
    ttk.Entry(goal,textvariable=goalvar).pack(side="left",fill="x",expand=True,padx=(0,8))
    ttk.Button(goal,text="Run research",command=lambda:work("Running AI research",lambda:ResearchAgent(ctx).run(goalvar.get().strip(),symbol.get().strip()),lambda ok,v:put(rt,v))).pack(side="right")

    # Paper agent
    runner=pages["runner"]; ttk.Label(runner,text="Evaluates deployed, validated strategies through paper risk checks.",style="Muted.TLabel").pack(anchor="w",pady=(0,10))
    ra=ttk.Frame(runner); ra.pack(fill="x",pady=(0,9)); interval=tk.StringVar(value="60"); auto_text=tk.StringVar(value="Auto-run stopped")
    pw,pt=box(runner,22); pw.pack(fill="both",expand=True)
    def one_cycle(): work("Running one paper cycle",lambda:TradingAgent(ctx).cycle(),lambda ok,v:put(pt,v))
    def auto_tick():
        nonlocal auto
        if not auto:return
        if busy: root.after(1000,auto_tick); return
        def done(ok,v):
            put(pt,v)
            if auto:
                try: delay=max(60,int(interval.get()))
                except ValueError: delay=60; interval.set("60")
                auto_text.set(f"Auto-run active · every {delay} seconds"); root.after(delay*1000,auto_tick)
        work("Automatic paper cycle",lambda:TradingAgent(ctx).cycle(),done)
    def start_auto():
        nonlocal auto
        try: sec=max(60,int(interval.get()))
        except ValueError: sec=60
        interval.set(str(sec)); auto=True; auto_text.set(f"Auto-run active · every {sec} seconds"); auto_tick()
    def stop_auto():
        nonlocal auto
        auto=False; auto_text.set("Auto-run stopped")
    ttk.Button(ra,text="Run one cycle",style="Accent.TButton",command=one_cycle).pack(side="left",padx=(0,7))
    ttk.Label(ra,text="Repeat (seconds):",style="Muted.TLabel").pack(side="left",padx=(8,5)); ttk.Entry(ra,textvariable=interval,width=7).pack(side="left",padx=(0,7))
    ttk.Button(ra,text="Start paper auto-run",command=start_auto).pack(side="left",padx=(0,7)); ttk.Button(ra,text="Stop",style="Stop.TButton",command=stop_auto).pack(side="left")
    ttk.Label(runner,textvariable=auto_text,style="Muted.TLabel").pack(anchor="w",pady=(0,9))
    def reset_paper():
        if not messagebox.askyesno("Enable paper mode","Clear the paper-only kill switch so simulated trades can run? This does not enable live trading.",parent=root): return
        try: ctx.risk.reset_kill("paper"); ctx.risk.reset_kill("paper_rules"); status.set("Paper kill switch cleared · live trading remains disabled")
        except Exception as e: messagebox.showerror("Could not reset",str(e),parent=root)
    ttk.Button(runner,text="Reset PAPER kill switch",command=reset_paper).pack(anchor="w",pady=(0,9))

    # Learning
    lp=pages["learning"]; la=ttk.Frame(lp); la.pack(fill="x",pady=(0,9)); lw,lt=box(lp,24); lw.pack(fill="both",expand=True)
    def refresh_learning():
        def load():
            return {"performance":ctx.tools.call("performance",{"mode":"paper"}),"journal":ctx.tools.call("journal_summary",{"scope":"paper"}),
                    "paper_trades":ctx.db.trades("paper")[-20:][::-1],"testnet_trades":ctx.db.trades("testnet")[-20:][::-1],
                    "failure_cases":ctx.tools.call("list_failures",{"status":"open","limit":15}),
                    "checks":ctx.tools.call("list_checks"),"lessons":ctx.db.q("SELECT ts,text,tags,validated FROM lessons ORDER BY id DESC LIMIT 15")}
        work("Loading trades and journal",load,lambda ok,v:put(lt,v))
    ttk.Button(la,text="Refresh trades and journal",command=refresh_learning).pack(side="left",padx=(0,7))
    ttk.Button(la,text="Run learning review",command=lambda:work("Reviewing closed trades",lambda:ctx.learning.review_cycle(),lambda ok,v:put(lt,v))).pack(side="left")

    # Connections
    cp=pages["connect"]
    canvas=tk.Canvas(cp,bg=bg,highlightthickness=0)
    cscroll=ttk.Scrollbar(cp,orient="vertical",command=canvas.yview)
    canvas.configure(yscrollcommand=cscroll.set)
    cscroll.pack(side="right",fill="y"); canvas.pack(side="left",fill="both",expand=True)
    content=ttk.Frame(canvas); cwindow=canvas.create_window((0,0),window=content,anchor="nw")
    content.bind("<Configure>",lambda _e:canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>",lambda e:canvas.itemconfigure(cwindow,width=e.width))
    canvas.bind("<MouseWheel>",lambda e:canvas.yview_scroll(-int(e.delta/120),"units"))
    cp=content
    ttk.Label(cp,text="AI model and data connections",font=("Segoe UI",14,"bold")).pack(anchor="w",pady=(0,7))
    ttk.Label(cp,text="API keys entered here stay in this running session; they are not saved to the project.",style="Muted.TLabel").pack(anchor="w",pady=(0,10))
    lf=ttk.LabelFrame(cp,text="AI provider",style="Card.TLabelframe",padding=12); lf.pack(fill="x",pady=(0,10))
    provider=tk.StringVar(value=ctx.settings.llm.provider); fast=tk.StringVar(value=ctx.settings.llm.fast_model); smart=tk.StringVar(value=ctx.settings.llm.smart_model)
    url=tk.StringVar(value=ctx.settings.llm.base_url or ""); key=tk.StringVar()
    for r,(label,var,vals) in enumerate((("Provider",provider,("mock","anthropic","openai")),("Fast model",fast,()),("Research model",smart,()),("Compatible API base URL",url,()),("API key · session only",key,()))):
        ttk.Label(lf,text=label,style="Muted.TLabel").grid(row=r,column=0,sticky="w",padx=(0,12),pady=4)
        ent=ttk.Combobox(lf,textvariable=var,values=vals,state="readonly") if vals else ttk.Entry(lf,textvariable=var,show="•" if r==4 else "")
        ent.grid(row=r,column=1,sticky="ew",pady=4)
    lf.columnconfigure(1,weight=1); con_status=ttk.Label(lf,text=f"Configured: {ctx.settings.llm.provider} · model calls can consume provider credits.",style="Muted.TLabel")
    con_status.grid(row=5,column=0,columnspan=2,sticky="w",pady=(7,3))
    def connect_llm():
        p=provider.get().strip(); env="TRADEAI_LLM_API_KEY"
        if p in ("anthropic","openai") and not (key.get().strip() or os.environ.get(env)):
            messagebox.showinfo("API key needed","Enter the provider key. It stays in this session.",parent=root); return
        if key.get().strip(): os.environ[env]=key.get().strip()
        cfg=replace(ctx.settings.llm,provider=p,fast_model=fast.get().strip() or ctx.settings.llm.fast_model,
                    smart_model=smart.get().strip() or ctx.settings.llm.smart_model,base_url=url.get().strip() or None,
                    api_key_env=env if p!="mock" else ctx.settings.llm.api_key_env)
        try:
            ctx.llm=make_client(cfg); ctx.settings=replace(ctx.settings,llm=cfg)
            con_status.configure(text=f"Client ready: {p} · {cfg.smart_model}. No test request sent.",foreground="#62d6a6")
            status.set("AI client configured · no test tokens used")
        except Exception as e: con_status.configure(text=f"Setup failed: {type(e).__name__}: {e}",foreground="#ff737d")
    ttk.Button(lf,text="Connect AI provider",style="Accent.TButton",command=connect_llm).grid(row=6,column=1,sticky="e",pady=(8,0))
    data=ttk.LabelFrame(cp,text="Market data",style="Card.TLabelframe",padding=12); data.pack(fill="x",pady=(0,10))
    ttk.Label(data,text=f"Configured: {ctx.settings.data_source} · public market data; private order routing is available only through the separate Testnet section below.",style="Muted.TLabel",wraplength=850).pack(anchor="w")
    ttk.Label(data,text="Research Lab supports public CCXT, Yahoo Finance, local candle files, and synthetic demo data.",style="Muted.TLabel").pack(anchor="w",pady=(5,0))
    bn=ttk.LabelFrame(cp,text="Binance Spot Testnet · virtual funds only",style="Card.TLabelframe",padding=12); bn.pack(fill="x",pady=(0,10))
    ttk.Label(bn,text="Use keys created specifically for Binance Spot Testnet. Keys remain in memory for this session. Account check sends no order; after connecting, you can explicitly route the AI agent to the sandbox.",style="Muted.TLabel",wraplength=850).grid(row=0,column=0,columnspan=2,sticky="w",pady=(0,7))
    test_key=tk.StringVar(); test_secret=tk.StringVar(); test_client={"client":None}; route_testnet=tk.BooleanVar(value=False)
    ttk.Label(bn,text="Testnet API key",style="Muted.TLabel").grid(row=1,column=0,sticky="w",padx=(0,12),pady=4)
    ttk.Entry(bn,textvariable=test_key).grid(row=1,column=1,sticky="ew",pady=4)
    ttk.Label(bn,text="Testnet secret",style="Muted.TLabel").grid(row=2,column=0,sticky="w",padx=(0,12),pady=4)
    ttk.Entry(bn,textvariable=test_secret,show="•").grid(row=2,column=1,sticky="ew",pady=4)
    def show_entry_paste_menu(event):
        entry=event.widget
        menu=tk.Menu(entry,tearoff=0)
        menu.add_command(label="Paste",command=lambda:entry.event_generate("<<Paste>>"))
        entry.focus_set()
        menu.tk_popup(event.x_root,event.y_root)
        menu.grab_release()
        return "break"
    def paste_into_entry(event):
        event.widget.event_generate("<<Paste>>")
        return "break"
    root.bind_class("TEntry","<Button-3>",show_entry_paste_menu)
    root.bind_class("TEntry","<Control-v>",paste_into_entry)
    root.bind_class("TEntry","<Shift-Insert>",paste_into_entry)
    bn.columnconfigure(1,weight=1)
    bn_status=ttk.Label(bn,text="Not connected · credentials are not saved to disk.",style="Muted.TLabel")
    bn_status.grid(row=3,column=0,columnspan=2,sticky="w",pady=(7,3))
    def connect_binance_testnet():
        k,sec=test_key.get().strip(),test_secret.get().strip()
        if not k or not sec:
            messagebox.showinfo("Testnet credentials needed","Create a Binance Spot Testnet key and secret, then enter them here. Do not paste them into chat.",parent=root)
            return
        def connect():
            from .brokers.live import BinanceSpotTestnetBroker
            broker=BinanceSpotTestnetBroker(ctx.settings,ctx.db,ctx.modes,k,sec)
            acct=broker.account()
            totals={"equity":round(acct["equity"],4),"free_USDT":round(acct["cash"],4),
                    "tracked_positions":len(acct["positions"])}
            return broker,totals
        def connected(ok,result):
            if not ok:
                test_client["client"]=None; ctx.testnet=None; bn_status.configure(text=f"Testnet connection failed: {result}",foreground="#ff737d"); return
            broker,totals=result; test_client["client"]=broker; ctx.testnet=broker; ctx.route_to_testnet=False; route_testnet.set(False)
            bn_status.configure(text="Connected to Binance Spot Testnet · virtual account: "+json.dumps(totals,ensure_ascii=False),foreground="#62d6a6")
            status.set("Binance Testnet connected · no order sent")
        work("Connecting to Binance Spot Testnet",connect,connected)
    ttk.Button(bn,text="Check Testnet connection",style="Accent.TButton",command=connect_binance_testnet).grid(row=4,column=1,sticky="e",pady=(8,0))
    def toggle_testnet_route():
        if not route_testnet.get():
            ctx.route_to_testnet=False
            badge.configure(text="PAPER MODE")
            status.set("AI agent routed back to internal paper trading")
            return
        if ctx.testnet is None:
            route_testnet.set(False); messagebox.showinfo("Connect first","Check the Binance Testnet connection before routing the agent.",parent=root); return
        if not messagebox.askyesno("Route AI to Testnet","Future paper-agent cycles can submit virtual orders to Binance Spot Testnet. No real funds are used. Continue?",parent=root):
            route_testnet.set(False); return
        if ctx.risk.is_killed("testnet"):
            if not messagebox.askyesno("Testnet kill switch is on","Reset the Testnet-only kill switch and allow future sandbox orders?",parent=root):
                route_testnet.set(False); return
            ctx.risk.reset_kill("testnet")
        ctx.route_to_testnet=True
        badge.configure(text="BINANCE SPOT TESTNET")
        status.set("AI paper-agent cycles are routed to Binance Spot Testnet · virtual funds only")
    ttk.Checkbutton(bn,text="Route future AI-agent cycles to Binance Spot Testnet",variable=route_testnet,command=toggle_testnet_route).grid(row=5,column=0,columnspan=2,sticky="w",pady=(8,2))
    def stop_testnet():
        ctx.route_to_testnet=False; route_testnet.set(False)
        ctx.risk.trigger_kill("testnet","manual stop from desktop app")
        badge.configure(text="PAPER MODE")
        bn_status.configure(text="Testnet kill switch ON · no further sandbox orders will be sent.",foreground="#ff737d")
        status.set("Binance Testnet stopped")
    ttk.Button(bn,text="STOP TESTNET ORDERS",style="Stop.TButton",command=stop_testnet).grid(row=6,column=1,sticky="e",pady=(6,0))
    comp=ttk.LabelFrame(cp,text="Computer use",style="Card.TLabelframe",padding=12); comp.pack(fill="x")
    cu=ctx.settings.computer_use
    ttk.Label(comp,text=f"Status: {'enabled' if cu.enabled else 'off'} · input: {'guarded allowlist only' if cu.allow_input else 'disabled'}",style="Muted.TLabel").pack(anchor="w")
    ttk.Label(comp,text="The bundled module can read screens when enabled. Broker/exchange windows (including Expert Option) are blocked; computer use cannot place trades or bypass platform restrictions.",style="Muted.TLabel",wraplength=850).pack(anchor="w",pady=(5,0))

    def refresh_loop(): refresh_home(); root.after(15000,refresh_loop)
    pump(); refresh_loop()
    root.protocol("WM_DELETE_WINDOW",lambda:(stop_auto(),root.destroy()))
    root.mainloop()

def run_app(ctx, port: int = 8765):
    try:
        import webview  # optional native web window
    except ImportError:
        print("TradeAI app: opening native dashboard (no browser or localhost required)")
        _run_tk_app(ctx)
        return

    import uvicorn
    token = secrets.token_urlsafe(16)
    url = f"http://127.0.0.1:{port}/?t={token}"
    srv = uvicorn.Server(uvicorn.Config(create_ui(ctx, token), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    try:
        deadline = threading.Event()
        for _ in range(300):
            if srv.started:
                break
            if not thread.is_alive():
                raise RuntimeError("The local dashboard server stopped before it became ready.")
            deadline.wait(0.05)
        if not srv.started:
            raise TimeoutError("The local dashboard server did not become ready.")
        print("TradeAI app:", url, "(Ctrl+C to quit)")
        webview.create_window("TradeAI", url, width=820, height=760)
        webview.start()
    except KeyboardInterrupt:
        pass
    finally:
        srv.should_exit = True
