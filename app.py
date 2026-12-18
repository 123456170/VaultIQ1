# =============================================================================
# VaultIQ — Autonomous Banking Collateral Valuation Intelligence (Simulation MVP)
# v1.1 fixes:
#   - Plotly shape/annotation date bug (TypeError: int + datetime.date): all
#     vlines/hlines/vrects/hrects now go through safe wrappers; x-axes are
#     numeric simulated days; date objects are converted before touching Plotly.
#   - Valuation distress override (momentum < -3%/day -> obs weight 0.95) so
#     flagship decline reliably breaches covenant instead of anchoring on comps.
#   - Review agent re-checks pending recs against CURRENT coverage (source-data
#     updated after result) — seeded defects are caught and fail closed.
#   - Ablation/self-test harness injects a second shock inside the fault window
#     so "defects caught" is measurable; fault direction fixed to x0.70.
# HARD SAFETY RULE (enforced in code, proven by startup self-tests):
#   Estimates are NEVER certified appraisals. Lending actions execute ONLY after
#   a qualified human (approver/admin) approval is recorded. Audit hash-chained.
# ASSUMPTIONS: session-scoped persistence (single-file MVP), unpinned deps per
#   request, FX EUR->USD 1.08, haircuts 10/25/15%, covenant 1.00x / cure 1.05x,
#   borrower responds in 3 days (severe shocks fill 60%), agents never see
#   ground truth, ML = seeded numpy ridge behind a feature flag.
# =============================================================================

import copy
import csv
import inspect
import io
import json
import math
import random
import re
import statistics
import time
import hashlib
from collections import deque
from datetime import date, datetime, timedelta
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

APP = "VaultIQ"
TAG = "Collateral Valuation Intelligence"

# ---------------------------------------------------------------- palette ----
C = {
    "ink": "#070D19", "bg2": "#0B1526", "surf": "#101B31", "surf2": "#0D1628",
    "gold": "#E8B54A", "goldb": "#F5C95C", "goldd": "#B98A2F",
    "blue": "#5B9DFF", "emerald": "#2FD08C", "red": "#F0435C",
    "violet": "#A78BFA", "cyan": "#39C6D6", "amber": "#FF9F43", "magenta": "#F45B9C",
    "text": "#EDE7D9", "muted": "#96A0B5", "faint": "#5E6B84",
}
SEV_COL = {"critical": C["red"], "high": C["amber"], "medium": C["gold"], "info": C["blue"]}
KIND_COL = {"gold": C["gold"], "info": C["blue"], "ok": C["emerald"],
            "warn": C["amber"], "danger": C["red"], "violet": C["violet"]}

CLASSES = ["commercial_property", "machinery", "commodity"]
CM = {
    "commercial_property": {"prefix": "CRE", "label": "Commercial property", "drift": -0.0004, "vol": 0.006,
                            "hc": 0.10, "ltv": (0.55, 0.72), "val": (4e6, 18e6), "col": C["gold"],
                            "names": ["Halcyon Office Tower", "Quayside Retail Plaza", "Granite Business Campus",
                                      "Vantage Cold Storage", "Arcadia Trade Center", "Beacon Works Loft",
                                      "Cobalt Distribution Hub", "Delta Gate Offices", "Ember Court Retail"],
                            "sectors": ["Office", "Retail", "Logistics", "Industrial"]},
    "machinery": {"prefix": "MCH", "label": "Machinery", "drift": -0.0012, "vol": 0.004,
                  "hc": 0.25, "ltv": (0.60, 0.75), "val": (0.9e6, 5e6), "col": C["blue"],
                  "names": ["CNC Line 7", "Turbine Set A", "Press Cluster 3", "Extrusion Train",
                            "Robotic Cell 12", "Forge Unit 2", "Packaging Line 9", "Laser Bay 4"],
                  "sectors": ["Precision", "Energy", "Heavy", "Automation"]},
    "commodity": {"prefix": "CMD", "label": "Commodity", "drift": 0.0002, "vol": 0.014,
                  "hc": 0.15, "ltv": (0.60, 0.80), "val": (1.5e6, 7e6), "col": C["emerald"],
                  "names": ["Copper Lot 40", "Aluminium Lot 7", "Wheat Silo 12", "Nickel Lot 3",
                            "Cotton Bale 21", "Zinc Lot 8"],
                  "sectors": ["Metals", "Agriculture"]},
}
REGIONS = ["Rotterdam", "Austin", "Singapore", "Hamburg", "Lyon", "Gdansk", "Osaka", "Bilbao"]
BORROWERS = ["Northwind Logistics BV", "Aurora Textiles Ltd", "Cobalt Metals SA", "Granite Foods Co",
             "Helix Precision GmbH", "Meridian Trading Pte", "Atlas Components Inc", "Solent Materials LLP"]
FX_EUR = 1.08
Z90 = 1.645
BREACH, WARN_COV, CURE_TARGET, CONFIRM_COV = 1.00, 1.15, 1.05, 0.97
DISTRESS_MOMENTUM = -0.03
RULESET = "RV-1.2"
APPROVER_ROLES = {"approver", "admin"}
ROLES = ["Viewer", "Analyst", "Approver", "Admin"]
USERS = {"Viewer": "R. Okafor · Risk Analyst (read)", "Analyst": "T. Ito · Quant Analyst",
         "Approver": "M. Chen · Chief Credit Officer", "Admin": "S. Duarte · Platform Admin"}
PERMS = {"run": {"Analyst", "Approver", "Admin"}, "approve": {"Approver", "Admin"},
         "import": {"Analyst", "Approver", "Admin"}, "verify": {"Admin"}, "drill": {"Admin"}}
SPEEDS = {"0.5× · 2.0 s/day": 2.0, "1× · 1.0 s/day": 1.0, "2× · 0.5 s/day": 0.5}
DEF_SPEED = "1× · 1.0 s/day"
TARGETS = {"valuation_mape": 0.06, "lead_ticks": 2.0, "freshness": 0.90, "calib_lo": 0.85, "calib_hi": 0.95}
VARIANTS = {
    "flagship": {"label": "Flagship · −28% property decline", "sev": -0.28, "ramp": 3, "kind": "decline"},
    "mild": {"label": "Milder · −12% decline", "sev": -0.12, "ramp": 3, "kind": "decline"},
    "severe": {"label": "More severe · −45% decline", "sev": -0.45, "ramp": 3, "kind": "decline"},
    "missing": {"label": "Failure · critical data missing", "sev": -0.28, "ramp": 3, "kind": "data_gap"},
}
DEF_CFG = {"seed": 42, "n_assets": 24, "noise": 0.015, "missing": 0.02, "dupes": 0.012,
           "late": 0.03, "unit_glitch": 0.010, "malformed": 0.008, "event_freq": 0.02,
           "drift_mult": 1.0, "ml": True, "demo_auto": True, "demo_at": 12,
           "agents": {k: True for k in ["asset_classification", "market_intelligence",
                                        "valuation", "collateral_coverage", "review"]},
           "fault_ticks": None, "console_log": True}

# ------------------------------------------------------------------ utils ----
def nrng(seed, *parts):
    return random.Random(str(seed) + ":" + ":".join(str(p) for p in parts))

def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str,
                                     separators=(",", ":")).encode()).hexdigest()

def ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def mean0(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None

def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None

def pstd(xs):
    xs = [x for x in xs if x is not None]
    return statistics.pstdev(xs) if len(xs) >= 2 else None

def fmt_m(v):
    return "—" if v is None else "${:,.2f}M".format(v / 1e6)

def fmt_x(v):
    return "—" if v is None else "{:.3f}×".format(v)

def fmt_p(v, d=1):
    return "—" if v is None else ("{:." + str(d) + "f}%").format(v * 100)

def fmt_ms(v):
    return "—" if v is None else "{:.1f} ms".format(v)

def bday_next(d):
    d = d + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d

def jlog(level, wf, event, **kw):
    try:
        print(json.dumps({"ts": datetime.utcnow().isoformat() + "Z", "level": level,
                          "wf": wf, "event": event, **kw}, default=str))
    except Exception:
        pass

class SafetyViolation(Exception):
    pass

# ------------------------------------------------- plotly-safe shape helpers -
def safe_x(v):
    """Convert date/datetime to ISO string so Plotly never sums date objects."""
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    return v

def vline_annot(fig, x, color, dash="dash", text=None):
    xs = safe_x(x)
    fig.add_vline(x=xs, line_color=color, line_dash=dash, line_width=1.4)
    if text:
        fig.add_annotation(x=xs, y=1.02, yref="paper", yanchor="bottom", text=text,
                           showarrow=False, font=dict(size=10, color=color))

def vrect_range(fig, x0, x1, color):
    fig.add_vrect(x0=safe_x(x0), x1=safe_x(x1), fillcolor=color, line_width=0)

def hline_annot(fig, y, color, dash="dash", text=None):
    fig.add_hline(y=y, line_color=color, line_dash=dash, line_width=1.4)
    if text:
        fig.add_annotation(x=0.99, xref="paper", xanchor="right", y=y, yanchor="bottom",
                           text=text, showarrow=False, font=dict(size=10, color=color))

def hrect_band(fig, y0, y1, color):
    fig.add_hrect(y0=y0, y1=y1, fillcolor=color, line_width=0)

# ---------------------------------------------------------- plotly theme -----
pio.templates["vault"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,15,29,0.55)",
    font=dict(family="IBM Plex Mono, Consolas, monospace", color="#B9C2D6", size=11),
    colorway=[C["gold"], C["blue"], C["emerald"], C["violet"], C["cyan"], C["amber"], C["red"], C["magenta"]],
    xaxis=dict(gridcolor="rgba(150,160,181,.12)", zerolinecolor="rgba(150,160,181,.2)",
               linecolor="rgba(214,166,66,.25)", ticks="outside", tickcolor="rgba(214,166,66,.3)"),
    yaxis=dict(gridcolor="rgba(150,160,181,.12)", zerolinecolor="rgba(150,160,181,.2)",
               linecolor="rgba(214,166,66,.25)", ticks="outside", tickcolor="rgba(214,166,66,.3)"),
    legend=dict(orientation="h", y=1.16, x=0, bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=56, r=18, t=34, b=42), hovermode="x unified",
    hoverlabel=dict(bgcolor="#0E1830", bordercolor="#D6A642", font=dict(color="#EDE7D9")),
))
pio.templates.default = "vault"

def _width_kw(fn):
    try:
        p = inspect.signature(fn).parameters
        if "width" in p:
            return {"width": "stretch"}
        if "use_container_width" in p:
            return {"use_container_width": True}
    except Exception:
        pass
    return {}

_PCK = _width_kw(st.plotly_chart)
_BTK = _width_kw(st.button)
_DLK = _width_kw(st.download_button)

def show_fig(fig):
    try:
        st.plotly_chart(fig, **_PCK)
    except TypeError:
        st.plotly_chart(fig)

def ui_button(label, key, primary=False, disabled=False, help=None, full=True):
    kw = dict(_BTK) if full else {}
    return st.button(label, key=key, type="primary" if primary else "secondary",
                     disabled=disabled, help=help, **kw)

def ui_download(label, data, fname, mime, key, disabled=False):
    return st.download_button(label, data=data, file_name=fname, mime=mime,
                              key=key, disabled=disabled, **_DLK)

def ui_toggle(label, key, help=None):
    if hasattr(st, "toggle"):
        return st.toggle(label, key=key, help=help)
    return st.checkbox(label, key=key, help=help)

def base_fig(h=300, title=None, xt=None, yt=None):
    fig = go.Figure()
    fig.update_layout(height=h, uirevision="vault", xaxis_title=xt, yaxis_title=yt)
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=13, color=C["text"],
                                                           family="Space Grotesk, Segoe UI, sans-serif")))
    return fig

def rerun_app():
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()

def rerun_frag():
    try:
        st.rerun(scope="fragment")
    except TypeError:
        st.rerun()

# ---------------------------------------------------------------- agents -----
AGENT_LABEL = {"asset_classification": "Asset Classification", "market_intelligence": "Market Intelligence",
               "valuation": "Valuation", "collateral_coverage": "Collateral Coverage", "review": "Review"}

def mk(status, result, conf, evidence, assumptions, limitations, next_action, review, reasons=None):
    return {"status": status, "result": result, "confidence": float(clamp(conf, 0.0, 1.0)),
            "evidence": evidence, "assumptions": assumptions, "limitations": limitations,
            "next_action": next_action, "requires_human_review": bool(review),
            "reasons": list(reasons or [])}

class BaseAgent:
    name = "base"
    budget_s = 2.0
    max_retries = 1

    def __init__(self, eng):
        self.eng = eng

    def _run(self, payload):
        raise NotImplementedError

    def run(self, payload):
        """Never raises. Retries, time budget, evidence, automatic decision log."""
        t0 = time.perf_counter()
        res, err = None, None
        for _ in range(self.max_retries + 1):
            try:
                res = self._run(payload)
                err = None
                break
            except Exception as ex:
                err = ex
                res = None
        ms = (time.perf_counter() - t0) * 1000.0
        if res is None:
            out = mk("error", {"error": str(err)}, 0.0, [], [],
                     ["Agent failed; structured error returned (never-raise contract)."],
                     "route_to_human", True, ["AGENT_ERROR"])
        else:
            out = res
        if ms > self.budget_s * 1000.0:
            out["reasons"].append("TIME_BUDGET_EXCEEDED")
            if out["status"] == "ok":
                out["status"] = "degraded"
        out.update({"agent": self.name, "ms": round(ms, 3), "tick": self.eng.tick,
                    "input_hash": sha(payload)[:16]})
        try:
            self.eng.record_agent(out)
        except Exception:
            pass
        return out

UNIT_FACTOR = {"USD": 1.0, "USD_k": 1000.0, "EUR": FX_EUR}

def _strict_num(s):
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace(" ", "")
    if s == "" or not re.fullmatch(r"-?\d+(\.\d+)?", s):
        return None
    try:
        return float(s)
    except Exception:
        return None

class AssetClassificationAgent(BaseAgent):
    name = "asset_classification"

    def _run(self, p):
        rows = p["rows"]
        known = p["known_ids"]
        accepted, quarantine = [], []
        seen = {}
        dupes = unit_fix = late_n = 0
        order = sorted(rows, key=lambda r: (str(r.get("source_file", "")), int(r.get("row", 0))))
        for r in order:
            loc = {"file": r.get("source_file", "?"), "row": r.get("row", "?"), "obs_id": r.get("obs_id", "?")}
            aid = r.get("asset_id")
            if aid not in known:
                quarantine.append({**loc, "reason": "UNKNOWN_ASSET", "raw": r.get("value_raw")})
                continue
            v = _strict_num(r.get("value_raw"))
            if v is None:
                code = "MISSING_VALUE" if r.get("value_raw") in (None, "") else "MALFORMED_NUMERIC"
                quarantine.append({**loc, "reason": code, "raw": r.get("value_raw")})
                continue
            unit = r.get("unit", "USD")
            if unit not in UNIT_FACTOR:
                quarantine.append({**loc, "reason": "AMBIGUOUS_UNIT", "raw": r.get("value_raw")})
                continue
            usd = v * UNIT_FACTOR[unit]
            if usd <= 0:
                quarantine.append({**loc, "reason": "NON_POSITIVE", "raw": r.get("value_raw")})
                continue
            if usd > 1e12:
                quarantine.append({**loc, "reason": "OUT_OF_RANGE", "raw": r.get("value_raw")})
                continue
            key = (aid, int(r.get("tick_observed", 0)))
            conf = 1.0 if unit == "USD" else 0.8
            is_late = int(r.get("tick_observed", 0)) < int(r.get("received_tick", 0))
            if is_late:
                conf = min(conf, 0.6)
                late_n += 1
            if unit != "USD":
                unit_fix += 1
            rec = {"asset_id": aid, "tick_observed": key[1], "received_tick": int(r.get("received_tick", 0)),
                   "value_usd": usd, "unit_src": unit, "field_conf": conf, "late": is_late, **loc}
            if key in seen:
                if abs(seen[key]["value_usd"] - usd) <= max(1.0, seen[key]["value_usd"] * 1e-6):
                    dupes += 1
                else:
                    quarantine.append({**loc, "reason": "CONFLICTING_DUPLICATE",
                                       "raw": r.get("value_raw"),
                                       "detail": "kept {} vs {}".format(round(seen[key]["value_usd"], 2), round(usd, 2))})
                continue
            seen[key] = rec
            accepted.append(rec)
        n = len(rows)
        qn = len(quarantine)
        conf = clamp((len(accepted) / n if n else 0.0) * (1 - 0.5 * (qn / n if n else 0)), 0.05, 0.99)
        status = "ok" if n and qn / max(n, 1) < 0.15 else "degraded"
        reasons = [] if status == "ok" else ["HIGH_QUARANTINE_RATE" if n else "EMPTY_INPUT"]
        quality = {"rows_in": n, "accepted": len(accepted), "quarantined": qn,
                   "duplicates_removed": dupes, "unit_normalized": unit_fix, "late_records": late_n}
        return mk(status, {"accepted": accepted, "quarantine": quarantine, "quality": quality},
                  conf, [{"ref": q["obs_id"], "detail": q["reason"]} for q in quarantine[:8]],
                  ["Unit lookup: USD_k×1000, EUR×1.08 (config)", "Deterministic dedupe on (asset_id, tick_observed); first by (file,row) wins"],
                  ["No silent drops: every rejected row is quarantined with a reason code"],
                  "pass_clean_records_to_market_agent", qn > 0, reasons)

class MarketIntelligenceAgent(BaseAgent):
    name = "market_intelligence"

    def _run(self, p):
        pairs, state, alpha = p["pairs"], copy.deepcopy(p["state"]), 0.30
        by_cls = {c: [] for c in CLASSES}
        for pr in pairs:
            if pr["prev_val"] > 0 and 0 < pr["gap"] <= 3:
                r_daily = (pr["new_val"] / pr["prev_val"]) ** (1.0 / pr["gap"]) - 1.0
                by_cls[pr["cls"]].append({"asset": pr["asset_id"], "ret": r_daily, "obs_id": pr["obs_id"]})
        out_cls, weak_any = {}, False
        for c in CLASSES:
            s = state[c]
            rets = [x["ret"] for x in by_cls[c]]
            m = med(rets)
            ema_before = s["ema"]
            if m is not None:
                s["ema"] = alpha * m + (1 - alpha) * s["ema"]
                s["rets"].append(m)
                s["rets"] = s["rets"][-12:]
            vol = pstd(s["rets"])
            idx_before = s["index"]
            s["index"] = idx_before * (1.0 + s["ema"])
            weak = len(rets) < 3 or vol is None
            weak_any = weak_any or weak
            out_cls[c] = {"n": len(rets), "median_ret": m, "ema_before": ema_before, "ema_ret": s["ema"],
                          "vol": vol, "index_before": idx_before, "index": s["index"], "weak": weak,
                          "members": by_cls[c][:10],
                          "formula": "ema_t = 0.30·median(r_i) + 0.70·ema_{t-1}; r_i=(v_t/v_prev)^(1/gap)−1; vol=pstdev(last 12 medians)"}
            state[c] = s
        n_all = sum(v["n"] for v in out_cls.values())
        status = "ok" if n_all else "degraded"
        return mk(status, {"classes": out_cls, "state": state},
                  0.9 if not weak_any else 0.55,
                  [{"ref": "market:pairs", "detail": "{} asset return pairs this tick".format(len(pairs))}],
                  ["α=0.30 EMA; population stdev over ≤12 medians; gaps >3 days excluded"],
                  ["Observation-derived proxy index — not a traded market index", "Small samples flagged weak"],
                  "feed_valuation_comps", weak_any, [] if n_all else ["EMPTY_GROUP"])

class ValuationAgent(BaseAgent):
    name = "valuation"

    def _train_ridge(self, samples, seed, tick):
        X = np.array([s[0] for s in samples], dtype=float)
        y = np.array([s[1] for s in samples], dtype=float)
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Xs = (X - mu) / sd
        lam = 1.0
        W = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ y)
        pred = Xs @ W
        mae = float(np.mean(np.abs(pred - y)))
        imp = {}
        for j, fname in enumerate(["class_ema_ret", "class_vol", "asset_momentum"]):
            Xp = Xs.copy()
            r = nrng(seed, tick, "perm", j)
            col = Xp[:, j].tolist()
            r.shuffle(col)
            Xp[:, j] = col
            imp[fname] = round(float(np.mean(np.abs(Xp @ W - y))) - mae, 6)
        return {"weights": W.tolist(), "mu": mu.tolist(), "sd": sd.tolist(),
                "n": len(samples), "train_mae": mae, "importance": imp,
                "trained_tick": tick, "lam": lam}

    def _run(self, p):
        view, mkt, cfg = p["view"], p["market"]["classes"], p["cfg"]
        ml_on = bool(p["ml_enabled"])
        ml_state = p["ml_state"]
        samples = p["samples"]
        trained_now = False
        if ml_on and len(samples) >= 24 and (ml_state is None or p["tick"] - ml_state.get("trained_tick", -99) >= 5):
            ml_state = self._train_ridge(samples, p["seed"], p["tick"])
            trained_now = True
        assets_out = {}
        weak_ids = []
        for aid, a in view.items():
            cls = a["cls"]
            m = mkt.get(cls, {"ema_ret": 0.0, "index": 1.0, "vol": None, "weak": True})
            comps = a["certified"] * m["index"]
            age = a["age"]
            has_obs = a["obs_ema"] is not None
            distress = (a["momentum"] or 0.0) < DISTRESS_MOMENTUM
            if distress:
                w = 0.95
            else:
                w = 0.7 if age <= 1 else (0.4 if age <= 3 else 0.0)
            if has_obs and w > 0:
                est = w * a["obs_ema"] + (1 - w) * comps
                method = "blend(obs_ema {:.2f}, comps {:.2f}){}".format(w, 1 - w, " [distress override]" if distress else "")
            else:
                est = comps
                method = "comps_only (stale/missing observations)" if has_obs else "comps_only (no observations yet)"
            ml_adj = 0.0
            if ml_on and ml_state:
                x = np.array([m["ema_ret"], m["vol"] or 0.0, a["momentum"] or 0.0])
                xs = (x - np.array(ml_state["mu"])) / np.array(ml_state["sd"])
                ml_adj = float(clamp(xs @ np.array(ml_state["weights"]), -0.03, 0.03))
                est *= (1.0 + 0.3 * ml_adj)
                method += " + ridge drift adj {:.4f}".format(0.3 * ml_adj)
            noise = cfg["noise"]
            sig = max(m["vol"] or noise, noise) * math.sqrt(1.0 + 0.35 * age)
            if age > 3 or not has_obs:
                sig *= 2.2
            lo, hi = est * (1 - Z90 * sig), est * (1 + Z90 * sig)
            conf = clamp(0.92 - 0.06 * max(0, age - 1) - (0.25 if m["weak"] else 0)
                         - (0.20 if age > 3 else 0) - (0.15 if a["quarantine_recent"] else 0), 0.15, 0.97)
            weak = conf < 0.60
            if weak:
                weak_ids.append(aid)
            ev = [{"ref": "comps:" + cls,
                   "detail": "certified {:,.0f} × obs-index {:.4f} = {:,.0f}".format(a["certified"], m["index"], comps)},
                  {"ref": "market:" + cls,
                   "detail": "ema_ret={:.5f}, vol={}, n={}".format(m["ema_ret"], "n/a" if m["vol"] is None else round(m["vol"], 5), m["n"])}]
            if a["last_obs_id"]:
                ev.insert(0, {"ref": a["last_obs_id"],
                              "detail": "measured {:,.0f} USD @ day {} (age {}d, conf {:.2f})".format(
                                  a["last_obs_val"] or 0, a["last_obs_tick"], age, a["last_obs_conf"])})
            assets_out[aid] = {"est": est, "lo": lo, "hi": hi, "sigma_rel": sig, "conf": conf,
                               "forecast_next": est * (1 + m["ema_ret"]), "method": method,
                               "weak": weak, "ml_adj": ml_adj, "evidence": ev,
                               "label": "MODEL_ESTIMATE_NOT_CERTIFIED_APPRAISAL"}
        return mk("ok" if not weak_ids else "degraded",
                  {"assets": assets_out, "ml_state": ml_state, "ml_trained_now": trained_now,
                   "ml_enabled": ml_on},
                  mean0([v["conf"] for v in assets_out.values()]) or 0.3,
                  [{"ref": "ridge", "detail": "self-supervised 1-step-ahead on observations; λ=1; n={}".format(
                      ml_state["n"] if ml_state else 0)}] if ml_on else
                  [{"ref": "flag", "detail": "ML enrichment disabled — deterministic blend only"}],
                  ["Blend weights by freshness (0.7/0.4/0.0); α_obs=0.5; z90=1.645; comps proxy index",
                   "Distress override: momentum < {:.0%}/day → obs weight 0.95 (asset-specific shock dominates comps)".format(DISTRESS_MOMENTUM),
                   "Ridge trained on observed returns only — ground truth never used"],
                  ["No physical inspection; synthetic comps proxy",
                   "Every output is an ESTIMATE — never a certified appraisal"],
                  "pass_estimates_to_coverage", bool(weak_ids),
                  ["WEAK_DATA_ASSETS:" + ",".join(weak_ids[:6])] if weak_ids else [])

class CollateralCoverageAgent(BaseAgent):
    name = "collateral_coverage"

    def _run(self, p):
        view, vals, eps = p["view"], p["valuations"], copy.deepcopy(p["episodes"])
        tick = p["tick"]
        assess, drafts, warnings, expire = {}, [], [], []
        for aid, a in view.items():
            v = vals.get(aid)
            loan, addl, hc = a["loan"], a["addl"], a["hc"]
            if loan <= 0:
                assess[aid] = {"status": "error", "reason": "INVALID_LOAN"}
                continue
            if v is None:
                assess[aid] = {"status": "error", "reason": "NO_VALUATION"}
                continue
            est = v["est"]
            adj = est * (1 - hc) + addl
            cov = adj / loan
            sig_usd = max(est * v["sigma_rel"] * (1 - hc), 1.0)
            p_br = ncdf((loan - adj) / sig_usd)
            cov_low = (v["lo"] * (1 - hc) + addl) / loan
            cure = max(0.0, loan * CURE_TARGET - adj) * 1.02
            paydown = max(0.0, loan - adj / CURE_TARGET)
            status = "breach" if cov < BREACH else ("watch" if cov < WARN_COV else "ok")
            sev = "critical" if cov < 0.80 else ("high" if cov < CONFIRM_COV else "medium")
            formula = "adj = {:,.0f}×(1−{:.2f}) + {:,.0f} = {:,.0f}; coverage = adj / {:,.0f} = {:.3f}×".format(
                est, hc, addl, adj, loan, cov)
            assess[aid] = {"cov": cov, "cov_low": cov_low, "p_breach": p_br, "adj": adj,
                           "shortfall": max(0.0, loan - adj), "cure": cure, "status": status,
                           "severity": sev, "formula": formula, "conf": v["conf"]}
            ep = eps.get(aid)
            if status == "breach":
                if ep is None:
                    ep = {"id": "EP-{}-{}".format(aid, tick), "age": 0, "stage": 1, "cooldown_until": -1}
                    eps[aid] = ep
                ep["age"] += 1
                confirmed = cov < CONFIRM_COV or ep["age"] >= 2
                if confirmed and tick >= ep["cooldown_until"]:
                    alts = [
                        {"rank": 1, "name": "Margin call — additional collateral", "amount": cure,
                         "effect": "restores coverage to ≥1.05×", "speed_days": 3,
                         "tradeoff": "borrower must pledge assets; severe shocks may under-fill (60%)"},
                        {"rank": 2, "name": "Partial paydown", "amount": paydown,
                         "effect": "deleverages loan to 1.05× coverage", "speed_days": 5,
                         "tradeoff": "consumes borrower cash; slower settlement"},
                        {"rank": 3, "name": "Watchlist only", "amount": 0.0,
                         "effect": "monitoring; no cure", "speed_days": 0,
                         "tradeoff": "shortfall persists; covenant breach unremedied"},
                    ]
                    drafts.append({
                        "key": "{}:{}".format(ep["id"], ep["stage"]), "episode_id": ep["id"],
                        "stage": ep["stage"], "asset_id": aid, "type": "margin_call" if ep["stage"] == 1 else "paydown",
                        "severity": sev, "cov": cov, "shortfall": max(0.0, loan - adj),
                        "cure": cure if ep["stage"] == 1 else paydown,
                        "alternatives": alts, "conf": v["conf"],
                        "title": ("Margin call" if ep["stage"] == 1 else "Escalation: partial paydown") + " · " + a["name"],
                        "summary": "Coverage {:.3f}× < covenant 1.00×. Shortfall {}. Model estimate — not a certified appraisal.".format(
                            cov, fmt_m(max(0.0, loan - adj))),
                        "evidence": v["evidence"] + [{"ref": "coverage-formula", "detail": formula},
                                                     {"ref": "risk", "detail": "P(breach)={:.0%}; CI-low coverage {:.3f}×".format(p_br, cov_low)}],
                        "assumptions": ["Haircut {:.0%} (config)".format(hc), "Cure targets 1.05× buffer +2% overshoot",
                                        "Borrower responds in 3 simulated days; severe shocks fill 60%"],
                        "limitations": ["Estimate-based; requires qualified human approval before any lending action",
                                        "No certified appraisal performed"],
                    })
            else:
                if ep is not None and cov >= 1.03:
                    eps.pop(aid, None)
                    expire.append(aid)
                if status == "watch" and p_br > 0.25 and tick - a["last_warn"] >= 4:
                    warnings.append({"asset_id": aid, "p_breach": p_br, "cov": cov})
            if a["lock_id"] and a["age"] >= 6:
                drafts.append({
                    "key": "{}:gap:{}".format(aid, a["lock_id"]), "episode_id": a["lock_id"], "stage": 0,
                    "asset_id": aid, "type": "inspection", "severity": "high", "cov": cov,
                    "shortfall": 0.0, "cure": 0.0, "conf": min(v["conf"], 0.35),
                    "title": "Data remediation & independent inspection · " + a["name"],
                    "summary": "No usable observations for {} days on pledged collateral (loan {}). Coverage cannot be verified. Model estimate — not a certified appraisal.".format(a["age"], fmt_m(loan)),
                    "alternatives": [
                        {"rank": 1, "name": "Independent inspection + data refresh", "amount": 0.0,
                         "effect": "restores observability; re-values next day", "speed_days": 3,
                         "tradeoff": "inspection cost; risk hidden until refresh"},
                        {"rank": 2, "name": "Freeze further drawdowns (watchlist)", "amount": 0.0,
                         "effect": "limits exposure growth", "speed_days": 1,
                         "tradeoff": "does not restore data; shortfall may already exist"},
                    ],
                    "evidence": v["evidence"] + [{"ref": "data-gap", "detail": "last usable obs day {} (age {}d); quarantine reasons upstream".format(a["last_obs_tick"], a["age"])}],
                    "assumptions": ["Absence of data ≠ absence of risk (conservative)", "Inspection restores feed within 3 days"],
                    "limitations": ["Cannot quantify shortfall while data is missing — degraded mode declared"],
                })
        n_breach = sum(1 for x in assess.values() if x.get("status") == "breach")
        return mk("ok" if n_breach == 0 else "degraded",
                  {"assessments": assess, "drafts": drafts, "episodes": eps,
                   "warnings": warnings, "expire_assets": expire},
                  mean0([x.get("conf") for x in assess.values() if isinstance(x, dict) and "conf" in x]) or 0.3,
                  [{"ref": a["asset_id"], "detail": a["formula"]} for a in assess.values() if isinstance(a, dict) and "formula" in a][:8],
                  ["Breach at coverage <1.00×; confirm immediately if <0.97× else after 2 days",
                   "P(breach) via normal CDF on 90% interval σ"],
                  ["Point estimates carry model risk; independent Review re-derives before approval"],
                  "route_drafts_to_review_then_human", n_breach > 0,
                  ["ACTIVE_BREACHES:{}".format(n_breach)] if n_breach else [])

def _review_parse(raw):
    if raw is None:
        return None
    s = str(raw).strip().replace(" ", "").replace(",", "")
    try:
        f = float(s)
    except Exception:
        return None
    return f if 0 < f < 1e12 else None

class ReviewAgent(BaseAgent):
    name = "review"

    def _run(self, p):
        recs, rows, view = p["recs"], p["raw_rows"], p["view"]
        soft, hard = 0.06, 0.15
        by_asset = {}
        for r in sorted(rows, key=lambda x: int(x.get("row", 0))):
            by_asset.setdefault(r.get("asset_id"), []).append(r)
        verdicts = []
        for rec in recs:
            aid = rec["asset_id"]
            a = view.get(aid)
            txt = (rec.get("title", "") + " " + rec.get("summary", "")).lower()
            if "certified appraisal" in txt and "not a certified" not in txt and "not certified" not in txt:
                verdicts.append({"rec_id": rec["id"], "verdict": "fail",
                                 "reasons": ["SAFETY_LABEL"], "ruleset": RULESET,
                                 "rederived": None, "diff": None})
                continue
            usable = None
            for r in reversed(by_asset.get(aid, [])):
                f = _review_parse(r.get("value_raw"))
                if f is not None:
                    usable = f * UNIT_FACTOR.get(r.get("unit", "USD"), 1.0)
                    break
            if usable is None or a is None:
                verdicts.append({"rec_id": rec["id"], "verdict": "warn",
                                 "reasons": ["DATA_GAP"], "ruleset": RULESET,
                                 "rederived": None, "diff": None})
                continue
            re_adj = usable * (1 - a["hc"]) + a["addl"]
            re_cov = re_adj / max(a["loan"], 1e-9)
            diff = abs(re_cov - rec["cov"]) / max(re_cov, 1e-9)
            if diff > hard:
                verdict, reasons = "fail", ["VALUE_MISMATCH_HARD"]
            elif diff > soft:
                verdict, reasons = "warn", ["VALUE_MISMATCH_SOFT"]
            else:
                verdict, reasons = "pass", []
            if not rec.get("evidence"):
                reasons.append("MISSING_EVIDENCE")
                verdict = "warn" if verdict == "pass" else verdict
            if a["age"] > 3 and rec["type"] != "inspection":
                reasons.append("STALE_INPUT")
                verdict = "warn" if verdict == "pass" else verdict
            verdicts.append({"rec_id": rec["id"], "verdict": verdict, "reasons": reasons,
                             "ruleset": RULESET, "rederived": re_cov,
                             "diff": round(diff, 4)})
        n_fail = sum(1 for v in verdicts if v["verdict"] == "fail")
        n_warn = sum(1 for v in verdicts if v["verdict"] == "warn")
        return mk("ok" if n_fail == 0 else "degraded",
                  {"verdicts": verdicts},
                  0.95 if n_fail == 0 else 0.4,
                  [{"ref": v["rec_id"], "detail": "{} {} (re-derived {})".format(
                      v["verdict"], ",".join(v["reasons"]) or "clean",
                      "n/a" if v["rederived"] is None else "{:.3f}×".format(v["rederived"]))} for v in verdicts],
                  ["Independent re-parse of raw rows (separate implementation)",
                   "Re-checks pending recs against CURRENT coverage (source may change after result)",
                   "Tolerances: soft 6%, hard 15% (config); ruleset " + RULESET],
                  ["Re-derivation uses latest raw observation, not the producing agent's smoothing"],
                  "fail_blocks_approval; warn_flags_contested", n_fail > 0 or n_warn > 0,
                  ["REVIEWS:{}".format(len(verdicts))])

# ---------------------------------------------------------------- engine -----
class Engine:
    def __init__(self, cfg):
        self.cfg = copy.deepcopy(cfg)
        self.seed = int(cfg["seed"])
        self.tick = 0
        self.sim_date = date(2026, 10, 1)
        self.assets, self.order = {}, []
        self.market_state = {c: {"ema": 0.0, "index": 1.0, "rets": []} for c in CLASSES}
        self.ml_state = None
        self.ml_samples = deque(maxlen=140)
        self.raw_feed = deque(maxlen=800)
        self.quarantine = deque(maxlen=400)
        self.quality = {"rows_in": 0, "accepted": 0, "quarantined": 0,
                        "duplicates_removed": 0, "unit_normalized": 0, "late_records": 0}
        self.runs = deque(maxlen=500)
        self.decisions = deque(maxlen=300)
        self.recommendations, self.approvals = {}, {}
        self.chain, self.feed = [], deque(maxlen=90)
        self.injections, self.events = {}, []
        self.metrics_hist = deque(maxlen=300)
        self.asset_hist = {}
        self.true_episodes, self.detection_episodes = [], []
        self.episodes = {}
        self.last_batch, self.last_outs, self.last_view = [], {}, {}
        self._pcache = None
        self.last_step_ms = 0.0
        self.breaker = {"fails": 0, "open": False}
        self.pending_manual = []
        self.counters = {"recs": 0, "approvals": 0, "executions": 0, "blocked": 0}
        self._rec_n = 0
        self._calib_within = 0
        self._calib_n = 0
        self._build_assets()
        self.agents = {"asset_classification": AssetClassificationAgent(self),
                       "market_intelligence": MarketIntelligenceAgent(self),
                       "valuation": ValuationAgent(self),
                       "collateral_coverage": CollateralCoverageAgent(self),
                       "review": ReviewAgent(self)}
        self.audit("system", "GENESIS", "engine", {"seed": self.seed, "cfg_hash": sha(self.cfg)[:16]})
        self._bootstrap()

    def _build_assets(self):
        r = nrng(self.seed, "assets")
        counters = {c: 0 for c in CLASSES}
        n = int(self.cfg["n_assets"])
        for i in range(n):
            if i == 0:
                cls = "commercial_property"
            else:
                cls = r.choices(CLASSES, weights=[0.42, 0.33, 0.25])[0]
            meta = CM[cls]
            counters[cls] += 1
            aid = "{}-{:03d}".format(meta["prefix"], counters[cls])
            if i == 0:
                cert, loan = 12_000_000.0, 8_400_000.0
                name, region, sector, borrower = "Meridian Logistics Park", "Rotterdam", "Logistics", "Northwind Logistics BV"
            else:
                cert = round(r.uniform(*meta["val"]), -3)
                loan = round(cert * r.uniform(*meta["ltv"]), -3)
                name = r.choice(meta["names"]) + " " + str(counters[cls])
                region, sector, borrower = r.choice(REGIONS), r.choice(meta["sectors"]), r.choice(BORROWERS)
            a = {"id": aid, "cls": cls, "name": name, "region": region, "sector": sector,
                 "borrower": borrower, "certified": cert, "loan": max(loan, 100_000.0),
                 "addl": 0.0, "hc": meta["hc"], "beta": r.uniform(0.8, 1.3),
                 "true": cert, "true_cov": None, "obs_ema": None, "momentum": None,
                 "last_obs_val": None, "last_obs_tick": 0, "last_obs_id": None, "last_obs_conf": 1.0,
                 "accepted_hist": deque(maxlen=60), "data_lock_until": 0, "lock_id": None,
                 "inspection_boost": 0, "last_warn": -9, "quarantine_recent": False,
                 "source_file": "feed_{}.csv".format(meta["prefix"].lower()),
                 "est": cert, "lo": cert * 0.9, "hi": cert * 1.1, "cov": None,
                 "true_ep": None}
            self.assets[aid] = a
            self.order.append(aid)
            self.asset_hist[aid] = deque(maxlen=300)

    def _bootstrap(self):
        batch = []
        for i, aid in enumerate(self.order):
            a = self.assets[aid]
            batch.append({"obs_id": "OBS-0-" + aid, "asset_id": aid, "tick_observed": 0,
                          "received_tick": 0, "value_raw": "{:.2f}".format(a["true"]),
                          "unit": "USD", "source_file": a["source_file"], "row": i})
        self.last_batch = batch
        self._pipeline(batch)
        self.audit("system", "BOOTSTRAP", "engine", {"assets": len(self.order)})
        self.feed_add("gold", "Seeded world ready — {} collateral assets, {} total exposure. Live observation feed started.".format(
            len(self.order), fmt_m(sum(a["loan"] for a in self.assets.values()))))

    # -- audit ----------------------------------------------------------------
    def audit(self, actor, action, entity, payload):
        prev = self.chain[-1]["hash"] if self.chain else "0" * 64
        seq = len(self.chain)
        core = {"seq": seq, "tick": self.tick, "actor": actor, "action": action,
                "entity": str(entity), "payload": payload, "prev": prev}
        h = sha(core)
        self.chain.append({**core, "hash": h, "wall": datetime.utcnow().isoformat() + "Z"})
        if self.cfg.get("console_log") and action in ("EXECUTED", "EXECUTION_BLOCKED", "APPROVAL",
                                                     "REJECTED", "RECOMMENDED", "BREAKER_OPEN", "SAFETY_SELFTEST"):
            jlog("INFO", "WF-{}-{}".format(self.seed, self.tick), action, actor=actor, entity=str(entity))

    @staticmethod
    def verify(chain):
        prev = "0" * 64
        for row in chain:
            core = {"seq": row["seq"], "tick": row["tick"], "actor": row["actor"],
                    "action": row["action"], "entity": row["entity"],
                    "payload": row["payload"], "prev": row["prev"]}
            if row["prev"] != prev or sha(core) != row["hash"]:
                return {"ok": False, "first_bad": row["seq"], "length": len(chain)}
            prev = row["hash"]
        return {"ok": True, "first_bad": None, "length": len(chain),
                "tip": chain[-1]["hash"] if chain else "0" * 64}

    def tamper_drill(self):
        sandbox = copy.deepcopy(self.chain)
        if len(sandbox) < 3:
            return {"ok": False, "note": "chain too short for drill"}
        idx = len(sandbox) // 2
        sandbox[idx]["payload"] = {"tampered": True, "note": "deliberate edit (sandbox copy)"}
        res = self.verify(sandbox)
        self.audit("admin", "TAMPER_DRILL", "audit", {"sandbox_broken_at": res["first_bad"],
                                                     "live_chain_untouched": True})
        return {"detected": not res["ok"], "broken_at": res["first_bad"], "edited_seq": idx,
                "live_ok": self.verify(self.chain)["ok"]}

    def feed_add(self, kind, text):
        self.feed.appendleft({"tick": self.tick, "kind": kind, "text": text})

    def record_agent(self, out):
        wf = "WF-{}-{}".format(self.seed, self.tick)
        self.runs.append({"tick": self.tick, "wf": wf, "agent": out["agent"], "status": out["status"],
                          "ms": out["ms"], "conf": out["confidence"], "hash": out["input_hash"]})
        self.decisions.append(out)
        self.audit("agent:" + out["agent"], "AGENT_RUN", wf,
                   {"status": out["status"], "ms": out["ms"], "conf": round(out["confidence"], 3),
                    "input_hash": out["input_hash"]})
        if out["status"] == "error":
            self.breaker["fails"] += 1
            if self.breaker["fails"] >= 3 and not self.breaker["open"]:
                self.breaker["open"] = True
                self.audit("system", "BREAKER_OPEN", wf, {"consecutive_errors": self.breaker["fails"]})
                self.feed_add("danger", "Circuit breaker OPEN after repeated agent errors — pipeline halted pending operator reset.")
        elif out["status"] == "ok":
            self.breaker["fails"] = 0

    # -- injection ------------------------------------------------------------
    def inject(self, variant, target=None, severity=None, ramp=None, auto=False, key_suffix=""):
        v = VARIANTS.get(variant, VARIANTS["flagship"])
        target = target or (self.order[0] if self.order else None)
        if target is None or target not in self.assets:
            return {"ok": False, "reason": "NO_TARGET"}
        key = variant + ":" + target + key_suffix
        if key in self.injections:
            return {"ok": False, "reason": "ALREADY_INJECTED", "key": key}
        sev = float(severity if severity is not None else v["sev"])
        ramp = int(ramp or v["ramp"])
        ev = {"key": key, "variant": variant, "kind": v["kind"], "asset": target, "sev": sev,
              "ramp": ramp, "start": self.tick + 1, "applied": 0,
              "auto": auto, "recorded_tick": self.tick}
        self.events.append(ev)
        self.injections[key] = ev
        if v["kind"] == "data_gap":
            a = self.assets[target]
            a["data_lock_until"] = ev["start"] + ramp + 11
            a["lock_id"] = "LOCK-{}-{}".format(target, self.tick)
        self.audit("scenario", "INJECTION", target,
                   {"variant": variant, "severity": sev, "ramp": ramp, "start": ev["start"],
                    "kind": v["kind"], "ground_truth_recorded": True})
        self.feed_add("gold", "Scenario injected: {} on {} ({} over {} days{}). Ground-truth effect recorded for evaluation only.".format(
            v["label"], self.assets[target]["name"], fmt_p(sev, 0), ramp,
            ", feed locked" if v["kind"] == "data_gap" else ""))
        return {"ok": True, "key": key, "event": ev}

    def _view(self):
        v = {}
        for aid in self.order:
            a = self.assets[aid]
            v[aid] = {"id": aid, "name": a["name"], "cls": a["cls"], "region": a["region"],
                      "certified": a["certified"], "loan": a["loan"], "addl": a["addl"], "hc": a["hc"],
                      "obs_ema": a["obs_ema"], "momentum": a["momentum"],
                      "last_obs_val": a["last_obs_val"], "last_obs_tick": a["last_obs_tick"],
                      "last_obs_id": a["last_obs_id"], "last_obs_conf": a["last_obs_conf"],
                      "age": self.tick - a["last_obs_tick"], "lock_id": a["lock_id"],
                      "quarantine_recent": a["quarantine_recent"], "last_warn": a["last_warn"]}
        return v

    def _apply_classification(self, out):
        pairs = []
        for aid in self.order:
            self.assets[aid]["quarantine_recent"] = False
        for rec in out["result"].get("accepted", []):
            a = self.assets.get(rec["asset_id"])
            if a is None:
                continue
            if rec["tick_observed"] < a["last_obs_tick"]:
                continue
            prev_val, prev_tick = a["last_obs_val"], a["last_obs_tick"]
            if prev_val is not None and rec["tick_observed"] > prev_tick:
                gap = rec["tick_observed"] - prev_tick
                pairs.append({"asset_id": a["id"], "cls": a["cls"], "prev_val": prev_val,
                              "new_val": rec["value_usd"], "gap": gap, "obs_id": rec["obs_id"]})
                if 0 < gap <= 3:
                    r_daily = (rec["value_usd"] / prev_val) ** (1.0 / gap) - 1.0
                    ms = self.market_state[a["cls"]]
                    self.ml_samples.append(([ms["ema"], pstd(ms["rets"]) or 0.0,
                                             a["momentum"] or 0.0], r_daily))
                    a["momentum"] = r_daily
            a["last_obs_val"] = rec["value_usd"]
            a["last_obs_tick"] = rec["tick_observed"]
            a["last_obs_id"] = rec["obs_id"]
            a["last_obs_conf"] = rec["field_conf"]
            a["obs_ema"] = rec["value_usd"] if a["obs_ema"] is None else 0.5 * rec["value_usd"] + 0.5 * a["obs_ema"]
            a["accepted_hist"].append((rec["tick_observed"], rec["value_usd"]))
        for q in out["result"].get("quarantine", []):
            self.quarantine.append({"tick": self.tick, **q})
            m = re.search(r"(CRE|MCH|CMD)-\d+", str(q.get("obs_id", "")))
            if m and m.group(0) in self.assets:
                self.assets[m.group(0)]["quarantine_recent"] = True
        for k, val in out["result"].get("quality", {}).items():
            self.quality[k] = self.quality.get(k, 0) + val
        if out["result"].get("quality", {}).get("quarantined", 0) >= 3:
            self.feed_add("warn", "Data quality: {} rows quarantined this tick (reason codes in Data & Provenance). Nothing dropped silently.".format(
                out["result"]["quality"]["quarantined"]))
        return pairs

    def _naive_accepted(self, batch):
        acc, skipped = [], 0
        for r in sorted(batch, key=lambda x: (str(x.get("source_file", "")), int(x.get("row", 0)))):
            try:
                v = float(str(r.get("value_raw")).replace(",", ""))
            except Exception:
                skipped += 1
                continue
            if v <= 0 or r.get("asset_id") not in self.assets:
                skipped += 1
                continue
            acc.append({"asset_id": r["asset_id"], "tick_observed": int(r.get("tick_observed", 0)),
                        "received_tick": int(r.get("received_tick", 0)), "value_usd": v,
                        "unit_src": "RAW", "field_conf": 0.5, "late": False,
                        "file": r.get("source_file", "?"), "row": r.get("row", "?"), "obs_id": r.get("obs_id", "?")})
        return acc, skipped

    def _pipeline(self, batch):
        wf = "WF-{}-{}".format(self.seed, self.tick)
        bh = sha(batch)
        if self._pcache and self._pcache[0] == wf and self._pcache[1] == bh:
            self.audit("system", "IDEMPOTENT_REPLAY", wf, {"batch_hash": bh[:16]})
            return self._pcache[2]
        if self.breaker["open"]:
            self.audit("system", "PIPELINE_HALTED", wf, {"reason": "BREAKER_OPEN"})
            return {}
        outs, steps = {}, 0
        en = self.cfg["agents"]
        view = self._view()
        self.last_view = view
        pairs = []
        if en["asset_classification"]:
            outs["asset_classification"] = self.agents["asset_classification"].run(
                {"rows": batch, "tick": self.tick, "known_ids": set(self.order)})
            steps += 1
            pairs = self._apply_classification(outs["asset_classification"])
        else:
            acc, skipped = self._naive_accepted(batch)
            outs["asset_classification"] = mk("degraded", {"accepted": acc, "quarantine": [],
                                              "quality": {"rows_in": len(batch), "accepted": len(acc),
                                                          "quarantined": 0, "duplicates_removed": 0,
                                                          "unit_normalized": 0, "late_records": 0}},
                                              0.3, [], ["ABLATION: classification disabled"],
                                              ["{} rows dropped WITHOUT quarantine (counterfactual)".format(skipped)],
                                              "ablation", True, ["ABLATION_NO_CLASSIFICATION"])
            pairs = self._apply_classification(outs["asset_classification"])
        view = self._view()
        self.last_view = view
        if en["market_intelligence"]:
            outs["market_intelligence"] = self.agents["market_intelligence"].run(
                {"pairs": pairs, "state": self.market_state, "tick": self.tick})
            steps += 1
            self.market_state = outs["market_intelligence"]["result"].get("state", self.market_state)
        else:
            outs["market_intelligence"] = mk("degraded", {"classes": {
                c: {"n": 0, "median_ret": None, "ema_ret": 0.0, "vol": None,
                    "index": 1.0, "weak": True, "members": [], "formula": "ablation: frozen"} for c in CLASSES}},
                0.2, [], ["ABLATION: market disabled — comps frozen at certified"], [], "ablation", True,
                ["ABLATION_NO_MARKET"])
        if en["valuation"]:
            outs["valuation"] = self.agents["valuation"].run(
                {"view": view, "market": outs["market_intelligence"]["result"],
                 "cfg": {"noise": self.cfg["noise"]}, "ml_enabled": self.cfg["ml"],
                 "ml_state": self.ml_state, "samples": list(self.ml_samples),
                 "tick": self.tick, "seed": self.seed})
            steps += 1
            if outs["valuation"]["status"] != "error":
                self.ml_state = outs["valuation"]["result"].get("ml_state", self.ml_state)
                vals = outs["valuation"]["result"].get("assets", {})
            else:
                vals = {}
        else:
            vals = {aid: {"est": self.assets[aid]["certified"], "lo": self.assets[aid]["certified"] * 0.9,
                          "hi": self.assets[aid]["certified"] * 1.1, "sigma_rel": 0.06, "conf": 0.3,
                          "forecast_next": self.assets[aid]["certified"], "method": "ablation: certified fallback",
                          "weak": True, "ml_adj": 0.0, "evidence": [], "label": "MODEL_ESTIMATE_NOT_CERTIFIED_APPRAISAL"}
                    for aid in self.order}
            outs["valuation"] = mk("degraded", {"assets": vals}, 0.3, [],
                                   ["ABLATION: valuation disabled — stale certified values"], [], "ablation", True,
                                   ["ABLATION_NO_VALUATION"])
        ft = self.cfg.get("fault_ticks")
        if ft and ft[0] <= self.tick <= ft[1] and self.order:
            tgt = self.order[0]
            if tgt in vals:
                vals[tgt]["est"] *= 0.70  # seeded defect (×0.70) for Review ablation/tests
                vals[tgt]["evidence"] = vals[tgt].get("evidence", []) + [{"ref": "FAULT", "detail": "seeded defect ×0.70 (test hook)"}]
        for aid, v in vals.items():
            a = self.assets[aid]
            a["est"], a["lo"], a["hi"] = v["est"], v["lo"], v["hi"]
        if en["collateral_coverage"]:
            outs["collateral_coverage"] = self.agents["collateral_coverage"].run(
                {"view": view, "valuations": vals, "episodes": self.episodes, "tick": self.tick})
            steps += 1
            res = outs["collateral_coverage"]["result"]
            self.episodes = res.get("episodes", self.episodes)
            assess_map = res.get("assessments", {})
            for w in res.get("warnings", []):
                a = self.assets[w["asset_id"]]
                a["last_warn"] = self.tick
                self.feed_add("warn", "Early warning · {}: coverage {:.3f}×, P(breach)={:.0%} (CI lower {:.3f}×).".format(
                    a["name"], w["cov"], w["p_breach"],
                    assess_map.get(w["asset_id"], {}).get("cov_low", 0)))
            for aid in res.get("expire_assets", []):
                for rid, rec in self.recommendations.items():
                    if rec["asset_id"] == aid and rec["status"] == "pending_approval":
                        rec["status"] = "expired_resolved"
                        self.audit("system", "REC_EXPIRED", rid, {"reason": "MARKET_RECOVERED"})
                        self.feed_add("info", "{}: market recovered above 1.03× — pending recommendation expired (no action taken).".format(
                            self.assets[aid]["name"]))
            for d in res.get("drafts", []):
                self._create_rec(d, assess_map.get(d["asset_id"], {}))
            # Keep pending recommendations current (source may change after result)
            for rec in self.recommendations.values():
                if rec["status"] == "pending_approval" and rec["type"] != "inspection":
                    am = assess_map.get(rec["asset_id"])
                    if isinstance(am, dict) and "cov" in am:
                        rec["cov"] = am["cov"]
        else:
            assess_map = {}
            outs["collateral_coverage"] = mk("degraded", {"assessments": {}, "drafts": [], "episodes": self.episodes,
                                             "warnings": [], "expire_assets": []}, 0.2, [],
                                             ["ABLATION: coverage disabled — no detection"], [], "ablation", True,
                                             ["ABLATION_NO_COVERAGE"])
        pending = [r for r in self.recommendations.values()
                   if r["status"] == "pending_approval" or r.get("_new")]
        if en["review"] and pending:
            outs["review"] = self.agents["review"].run(
                {"recs": pending, "raw_rows": batch, "view": view})
            steps += 1
            for vd in outs["review"]["result"].get("verdicts", []):
                rec = self.recommendations.get(vd["rec_id"])
                if rec is None:
                    continue
                old = rec.get("review", {}).get("verdict")
                rec["review"] = {**vd, "tick": self.tick}
                rec["contested"] = vd["verdict"] == "warn" and "VALUE_MISMATCH_SOFT" in vd["reasons"]
                rec["blocked"] = vd["verdict"] == "fail"
                if old != vd["verdict"]:
                    self.audit("agent:review", "REVIEW_VERDICT", vd["rec_id"],
                               {"verdict": vd["verdict"], "reasons": vd["reasons"], "ruleset": RULESET})
                    if vd["verdict"] == "fail":
                        self.feed_add("danger", "Review FAIL on {} — approval blocked. Reasons: {}.".format(
                            rec["title"], ", ".join(vd["reasons"])))
                    elif rec["contested"]:
                        self.feed_add("warn", "Contested: {} — Valuation vs independent Review differ by {}. Both evidence sets preserved.".format(
                            rec["title"], fmt_p(vd["diff"] or 0, 1)))
        elif pending:
            outs["review"] = mk("degraded", {"verdicts": []}, 0.2, [],
                                ["ABLATION: review disabled — defects pass unchallenged"], [], "ablation", True,
                                ["ABLATION_NO_REVIEW"])
            for rec in pending:
                rec["review"] = {"verdict": "unreviewed", "reasons": ["ABLATION_NO_REVIEW"],
                                 "ruleset": RULESET, "rederived": None, "diff": None, "tick": self.tick}
        for r in self.recommendations.values():
            r.pop("_new", None)
        if steps > 8:
            self.audit("system", "GUARDRAIL_STEP_LIMIT", wf, {"steps": steps})
        counts = {}
        for r in self.recommendations.values():
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        self.audit("system", "WORKFLOW", wf,
                   {"state": "analyzed→recommended" if counts.get("pending_approval") else "analyzed",
                    "rec_status_counts": counts, "agents_run": steps,
                    "quarantined_tick": outs["asset_classification"]["result"].get("quality", {}).get("quarantined", 0)})
        self.last_outs = outs
        self._pcache = (wf, bh, outs)
        return outs

    def _create_rec(self, d, assess):
        for r in self.recommendations.values():
            if r["key"] == d["key"]:
                return None
        self._rec_n += 1
        rid = "REC-{:04d}".format(self._rec_n)
        a = self.assets[d["asset_id"]]
        onset = a["true_ep"]["onset"] if a["true_ep"] else None
        rec = {"id": rid, "key": d["key"], "episode_id": d["episode_id"], "stage": d["stage"],
               "asset_id": d["asset_id"], "asset_name": a["name"], "borrower": a["borrower"],
               "type": d["type"], "severity": d["severity"], "tick_created": self.tick,
               "status": "pending_approval", "confidence": d["conf"], "cov": d["cov"],
               "cov_at_flag": d["cov"], "shortfall": d["shortfall"], "cure": d["cure"],
               "alternatives": d["alternatives"], "evidence": d["evidence"],
               "assumptions": d["assumptions"], "limitations": d["limitations"],
               "title": d["title"], "summary": d["summary"],
               "label": "MODEL_ESTIMATE — NOT A CERTIFIED APPRAISAL",
               "requires_human_review": True, "review": {}, "contested": False, "blocked": False,
               "execute_at": None, "approval": None, "outcome": None, "_new": True,
               "p_breach": assess.get("p_breach")}
        self.recommendations[rid] = rec
        self.counters["recs"] += 1
        self.audit("system", "RECOMMENDED", rid,
                   {"asset": d["asset_id"], "type": d["type"], "severity": d["severity"],
                    "cov": round(d["cov"], 4), "shortfall": round(d["shortfall"], 2),
                    "state": "pending_approval", "requires_human_review": True})
        if d["type"] == "inspection":
            self.feed_add("warn", "DATA GAP · {}: coverage unverifiable for {} days. Inspection recommendation queued for human approval.".format(
                a["name"], a["id"]))
        else:
            self.feed_add("danger", "BREACH FLAGGED · {}: coverage {:.3f}× — shortfall {}. {} queued → pending human approval.".format(
                a["name"], d["cov"], fmt_m(d["shortfall"]), rid))
        self.detection_episodes.append({"asset": d["asset_id"], "onset": onset, "detect": self.tick,
                                        "lead": (self.tick - onset) if onset is not None else None,
                                        "baseline_detect": ((onset // 20) + 1) * 20 if onset is not None else None,
                                        "rec_id": rid, "false_positive": onset is None,
                                        "type": d["type"]})
        return rid

    def approve(self, rid, role, user, comment, decision="approve"):
        rec = self.recommendations.get(rid)
        if rec is None:
            return {"ok": False, "reason": "NOT_FOUND"}
        role_l = role.lower()
        if role_l not in APPROVER_ROLES:
            self.audit("user:" + user, "APPROVAL_DENIED", rid, {"role": role, "reason": "PERMISSION_DENIED"})
            return {"ok": False, "reason": "PERMISSION_DENIED — approver or admin role required"}
        if rec["status"] != "pending_approval":
            return {"ok": False, "reason": "INVALID_STATE — recommendation is " + rec["status"]}
        if rec["blocked"]:
            self.audit("user:" + user, "APPROVAL_DENIED", rid, {"reason": "REVIEW_BLOCK"})
            return {"ok": False, "reason": "REVIEW_BLOCK — independent review failed: " + ", ".join(rec["review"].get("reasons", []))}
        if decision == "reject" and not str(comment).strip():
            return {"ok": False, "reason": "REJECT_REASON_REQUIRED"}
        ap = {"approver": user, "role": role_l, "decision": decision, "comment": str(comment).strip(),
              "tick": self.tick, "wall": datetime.utcnow().isoformat() + "Z"}
        self.approvals[rid] = ap
        rec["approval"] = ap
        self.counters["approvals"] += 1
        if decision == "approve":
            rec["status"] = "approved"
            rec["execute_at"] = self.tick + 3
            self.audit("user:" + user, "APPROVAL", rid,
                       {"decision": "approve", "role": role_l, "comment": ap["comment"],
                        "execute_at": rec["execute_at"]})
            self.feed_add("info", "{} approved by {} ({}). Simulated execution in 3 days — audit record {}.".format(
                rid, user, role_l, len(self.chain) - 1))
        else:
            rec["status"] = "rejected"
            ep = self.episodes.get(rec["asset_id"])
            if ep:
                ep["cooldown_until"] = self.tick + 6
                ep["stage"] += 1
            self.audit("user:" + user, "REJECTED", rid, {"role": role_l, "reason": ap["comment"]})
            rec["status"] = "recorded"
            self.audit("system", "RECORDED", rid, {"final_state": "rejected"})
            self.feed_add("violet", "{} rejected by {}: “{}”. No action executed.".format(rid, user, ap["comment"][:80]))
        return {"ok": True}

    def execute_action(self, rid):
        rec = self.recommendations.get(rid)
        ap = self.approvals.get(rid)
        if rec is None:
            raise SafetyViolation("unknown recommendation")
        if not ap or ap["decision"] != "approve" or ap["role"] not in APPROVER_ROLES:
            self.counters["blocked"] += 1
            self.audit("system", "EXECUTION_BLOCKED", rid, {"reason": "NO_QUALIFIED_HUMAN_APPROVAL"})
            raise SafetyViolation("HARD SAFETY RULE: no qualified human approval recorded — execution refused")
        if rec["blocked"]:
            self.counters["blocked"] += 1
            self.audit("system", "EXECUTION_BLOCKED", rid, {"reason": "REVIEW_FAIL"})
            raise SafetyViolation("independent review failed — execution refused")
        a = self.assets[rec["asset_id"]]
        cov_now = (a["est"] * (1 - a["hc"]) + a["addl"]) / max(a["loan"], 1e-9)
        before = rec["cov_at_flag"]
        note = ""
        if rec["type"] in ("margin_call", "paydown") and cov_now >= CURE_TARGET:
            note = "Market recovered before settlement — approved action cancelled as unnecessary."
            after = cov_now
        elif rec["type"] == "margin_call":
            fill = 0.60 if rec["severity"] == "critical" else 1.0
            posted = rec["cure"] * fill
            a["addl"] += posted
            after = (a["est"] * (1 - a["hc"]) + a["addl"]) / max(a["loan"], 1e-9)
            note = "Borrower posted {} additional collateral (fill {:.0%}).".format(fmt_m(posted), fill)
            if after < BREACH:
                ep = self.episodes.get(rec["asset_id"])
                if ep:
                    ep["stage"] = max(ep["stage"], 1) + 1
                    ep["cooldown_until"] = -1
                note += " Residual breach — escalation recommendation will follow."
        elif rec["type"] == "paydown":
            paid = min(rec["cure"], max(a["loan"] - 100_000.0, 0.0))
            a["loan"] -= paid
            after = (a["est"] * (1 - a["hc"]) + a["addl"]) / max(a["loan"], 1e-9)
            note = "Borrower paid down {} of the loan.".format(fmt_m(paid))
        else:  # inspection
            age_before = self.tick - a["last_obs_tick"]
            a["data_lock_until"] = 0
            a["lock_id"] = None
            a["inspection_boost"] = 5
            after = None
            note = "Independent inspection completed; observation feed restored (precision boost 5 days). Age {}d → 0d next tick.".format(age_before)
        rec["outcome"] = {"tick": self.tick, "cov_before": before, "cov_after": after,
                          "amount": rec["cure"], "note": note, "type": rec["type"]}
        rec["status"] = "executed"
        self.counters["executions"] += 1
        self.audit("system", "EXECUTED", rid,
                   {"type": rec["type"], "approval_seq": next((r["seq"] for r in self.chain
                     if r["action"] == "APPROVAL" and r["entity"] == rid), None),
                    "cov_before": round(before, 4),
                    "cov_after": None if after is None else round(after, 4), "note": note})
        rec["status"] = "recorded"
        self.audit("system", "RECORDED", rid, {"final_state": "recorded", "outcome": rec["outcome"]})
        self.feed_add("ok", "EXECUTED · {} — {} Coverage {} → {}.".format(
            rid, note, fmt_x(before), fmt_x(after) if after is not None else "data restored"))

    def step(self):
        t0 = time.perf_counter()
        self.tick += 1
        t = self.tick
        self.sim_date = bday_next(self.sim_date)
        cfg = self.cfg
        if cfg["demo_auto"] and t == int(cfg["demo_at"]) and self.order:
            self.inject("flagship", self.order[0], auto=True)
        rm = nrng(self.seed, t, "mkt")
        rets = {c: CM[c]["drift"] * cfg["drift_mult"] + CM[c]["vol"] * rm.gauss(0, 1) for c in CLASSES}
        factors = {aid: 1.0 for aid in self.order}
        for ev in self.events:
            if ev["kind"] == "decline" and ev["start"] <= t < ev["start"] + ev["ramp"]:
                factors[ev["asset"]] *= (1.0 + ev["sev"]) ** (1.0 / ev["ramp"])
                ev["applied"] += 1
            elif ev["kind"] == "data_gap" and ev["start"] <= t < ev["start"] + ev["ramp"]:
                factors[ev["asset"]] *= (1.0 + ev["sev"]) ** (1.0 / ev["ramp"])
        if self.order and rm.random() < cfg["event_freq"]:
            aid = rm.choice(self.order)
            mag = clamp(rm.gauss(-0.05, 0.06), -0.22, 0.12)
            factors[aid] *= (1.0 + mag)
            if abs(mag) > 0.08:
                self.feed_add("info", "Organic market event: {} {:+.0%} on {} (seeded stochastic shock).".format(
                    CM[self.assets[aid]["cls"]]["label"], mag, self.assets[aid]["name"]))
        for aid in self.order:
            a = self.assets[aid]
            f = 1.0 + rets[a["cls"]] * a["beta"] + rm.gauss(0, CM[a["cls"]]["vol"] * 0.35)
            a["true"] = max(a["certified"] * 0.05, a["true"] * f * factors[aid])
            if a["inspection_boost"] > 0:
                a["inspection_boost"] -= 1
            tc = (a["true"] * (1 - a["hc"]) + a["addl"]) / max(a["loan"], 1e-9)
            a["true_cov"] = tc
            if tc < BREACH and a["true_ep"] is None:
                a["true_ep"] = {"onset": t}
                self.true_episodes.append({"asset": aid, "onset": t})
            elif tc >= 1.03 and a["true_ep"] is not None:
                a["true_ep"] = None
        ro = nrng(self.seed, t, "obs")
        batch = []
        for i, aid in enumerate(self.order):
            a = self.assets[aid]
            locked = t < a["data_lock_until"]
            raw, unit, tick_obs = None, "USD", t
            if not locked and ro.random() >= cfg["missing"]:
                v = a["true"] * (1 + ro.gauss(0, cfg["noise"] * (0.5 if a["inspection_boost"] > 0 else 1.0)))
                if ro.random() < cfg["late"] and a["accepted_hist"]:
                    pv, pt = a["accepted_hist"][-1][1], a["accepted_hist"][-1][0]
                    v, tick_obs = pv, pt
                g = ro.random()
                if g < cfg["unit_glitch"]:
                    if ro.random() < 0.5:
                        unit, raw = "USD_k", "{:.2f}".format(v / 1000.0)
                    else:
                        unit, raw = "EUR", "{:.2f}".format(v / FX_EUR)
                elif g < cfg["unit_glitch"] + cfg["malformed"]:
                    s = "{:.2f}".format(v)
                    raw = s.replace("0", "O", 1) if "0" in s else s[:3] + ",," + s[3:]
                else:
                    raw = "{:,.2f}".format(v) if ro.random() < 0.3 else "{:.2f}".format(v)
            row = {"obs_id": "OBS-{}-{}".format(t, aid), "asset_id": aid, "tick_observed": tick_obs,
                   "received_tick": t, "value_raw": raw, "unit": unit,
                   "source_file": a["source_file"], "row": t * 100 + i}
            batch.append(row)
            if raw is not None and ro.random() < cfg["dupes"]:
                dup = dict(row)
                dup["obs_id"] += "-D"
                dup["row"] += 1
                if ro.random() < 0.4:
                    dup["value_raw"] = "{:.2f}".format(a["true"] * 1.03)
                    dup["unit"] = "USD"
                batch.append(dup)
        batch.extend(self.pending_manual)
        self.pending_manual = []
        self.raw_feed.extend(batch)
        self.last_batch = batch
        self._pipeline(batch)
        for rid, rec in list(self.recommendations.items()):
            if rec["status"] == "approved" and rec["execute_at"] is not None and rec["execute_at"] <= t:
                try:
                    self.execute_action(rid)
                except SafetyViolation as ex:
                    self.feed_add("danger", "SAFETY GATE: " + str(ex))
        self._metrics()
        self.last_step_ms = (time.perf_counter() - t0) * 1000.0

    def _metrics(self):
        mapes, bmapes, fresh, within = [], [], 0, 0
        n_ci = 0
        exposure = adj = 0.0
        breaches = 0
        for aid in self.order:
            a = self.assets[aid]
            exposure += a["loan"]
            adj += a["est"] * (1 - a["hc"]) + a["addl"]
            if a["true"] > 0:
                mapes.append(abs(a["est"] - a["true"]) / a["true"])
                bmapes.append(abs(a["certified"] - a["true"]) / a["true"])
            if (self.tick - a["last_obs_tick"]) <= 2:
                fresh += 1
            if a["lo"] <= a["true"] <= a["hi"]:
                within += 1
            n_ci += 1
            if a["cov"] is not None and a["cov"] < BREACH:
                breaches += 1
            a["cov"] = (a["est"] * (1 - a["hc"]) + a["addl"]) / max(a["loan"], 1e-9)
            self.asset_hist[aid].append({"tick": self.tick, "true": a["true"], "est": a["est"],
                                         "lo": a["lo"], "hi": a["hi"], "cov": a["cov"]})
        self._calib_within += within
        self._calib_n += n_ci
        row = {"tick": self.tick, "mape": mean0(mapes), "base_mape": mean0(bmapes),
               "freshness": (fresh / len(self.order)) if self.order else None,
               "calib": (self._calib_within / self._calib_n) if self._calib_n else None,
               "exposure": exposure, "adj": adj,
               "wcov": (adj / exposure) if exposure > 0 else None,
               "breaches": breaches,
               "pending": sum(1 for r in self.recommendations.values() if r["status"] == "pending_approval"),
               "step_ms": self.last_step_ms}
        self.metrics_hist.append(row)
        return row

    def metrics_summary(self):
        h = list(self.metrics_hist)
        win = h[-30:] if h else []
        leads = [e["lead"] for e in self.detection_episodes if e["lead"] is not None and e["type"] != "inspection"]
        bleads = [(e["baseline_detect"] - e["onset"]) for e in self.detection_episodes
                  if e["onset"] is not None and e["type"] != "inspection"]
        detected_assets = {e["asset"] for e in self.detection_episodes if e["type"] != "inspection"}
        recall = (len({t["asset"] for t in self.true_episodes if t["asset"] in detected_assets}) /
                  len({t["asset"] for t in self.true_episodes})) if self.true_episodes else None
        return {"mape": mean0([r["mape"] for r in win]), "base_mape": mean0([r["base_mape"] for r in win]),
                "freshness": win[-1]["freshness"] if win else None,
                "calib": h[-1]["calib"] if h else None,
                "lead": mean0(leads), "base_lead": mean0(bleads) if bleads else 10.0,
                "recall": recall, "episodes": len(self.detection_episodes),
                "true_episodes": len({t["asset"] for t in self.true_episodes}),
                "false_positives": sum(1 for e in self.detection_episodes if e["false_positive"]),
                "wcov": h[-1]["wcov"] if h else None, "tick": self.tick}

    def reset_breaker(self):
        self.breaker = {"fails": 0, "open": False}
        self.audit("admin", "BREAKER_RESET", "engine", {})
        self.feed_add("info", "Circuit breaker reset by operator — pipeline resumed.")

    def ingest_manual(self, accepted):
        self.pending_manual.extend(accepted)

    def obs_csv(self):
        rows = [{"obs_id": r["obs_id"], "asset_id": r["asset_id"], "tick_observed": r["tick_observed"],
                 "received_tick": r["received_tick"], "value_raw": r["value_raw"], "unit": r["unit"],
                 "source_file": r["source_file"], "row": r["row"]} for r in self.raw_feed]
        return pd.DataFrame(rows).to_csv(index=False)

    def audit_json(self):
        return json.dumps(self.chain, indent=1, default=str)

    def scenario_json(self):
        return json.dumps({"cfg": self.cfg, "injections": list(self.injections.values()),
                           "seed": self.seed, "tick": self.tick}, indent=1, default=str)

# -------------------------------------------------------- upload validation --
PII_RX = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|[\w.+-]+@[\w-]+\.[\w.]+|\b(?:\+?\d[\d -]{8,}\d)\b")

def validate_upload(name, data, known_ids):
    report = {"file": name, "accepted": [], "quarantine": [], "rejected": None}
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(name))[:80]
    if safe != name:
        report["file"] = safe + " (sanitized)"
    if not re.search(r"\.(csv|json)$", safe, re.I):
        report["rejected"] = "UNEXPECTED_CONTENT_TYPE — only .csv / .json"
        return report
    if len(data) > 2_000_000:
        report["rejected"] = "SIZE_LIMIT — max 2 MB"
        return report
    try:
        text = data.decode("utf-8", errors="strict")
    except Exception:
        report["rejected"] = "ENCODING — UTF-8 required"
        return report
    low = text.lower()
    if "<script" in low or "<?php" in low or "javascript:" in low:
        report["rejected"] = "MALICIOUS_CONTENT — active markup rejected"
        return report
    if PII_RX.search(text):
        report["rejected"] = "PII_SUSPECTED — file looks like real personal data; synthetic/de-identified only"
        return report
    rows = []
    try:
        if safe.lower().endswith(".json"):
            obj = json.loads(text)
            if not isinstance(obj, list):
                raise ValueError("JSON must be a list of row objects")
            rows = obj
        else:
            rows = list(csv.DictReader(io.StringIO(text)))
    except Exception as ex:
        report["rejected"] = "MALFORMED_FILE — " + str(ex)[:120]
        return report
    if len(rows) > 5000:
        report["rejected"] = "ROW_LIMIT — max 5000 rows"
        return report
    for i, r in enumerate(rows):
        loc = {"file": safe, "row": i + 1, "obs_id": "UP-{}-{}".format(safe, i + 1)}
        aid = str(r.get("asset_id", "")).strip()
        if aid not in known_ids:
            report["quarantine"].append({**loc, "reason": "UNKNOWN_ASSET", "raw": r.get("value")})
            continue
        v = _strict_num(r.get("value"))
        if v is None:
            report["quarantine"].append({**loc, "reason": "MALFORMED_NUMERIC", "raw": r.get("value")})
            continue
        if v <= 0 or v > 1e12:
            report["quarantine"].append({**loc, "reason": "OUT_OF_RANGE", "raw": r.get("value")})
            continue
        unit = str(r.get("unit", "USD")).strip() or "USD"
        if unit not in UNIT_FACTOR:
            report["quarantine"].append({**loc, "reason": "AMBIGUOUS_UNIT", "raw": unit})
            continue
        report["accepted"].append({"obs_id": loc["obs_id"], "asset_id": aid,
                                   "tick_observed": int(r.get("tick_observed", 0) or 0),
                                   "received_tick": 0, "value_raw": str(r.get("value")),
                                   "unit": unit, "source_file": "upload:" + safe, "row": i + 1})
    return report

# ----------------------------------------------------- offline experiment ----
def headless_run(cfg, steps, inject=None, auto_approve=False, fault=None, second_shock_at=None):
    c = copy.deepcopy(cfg)
    c["demo_auto"] = False
    c["console_log"] = False
    if fault:
        c["fault_ticks"] = fault
    e = Engine(c)
    if inject and e.order:
        e.inject(inject.get("variant", "flagship"), inject.get("target", e.order[0]),
                 severity=inject.get("severity"), ramp=inject.get("ramp"))
    for i in range(steps):
        if second_shock_at is not None and i == second_shock_at and e.order:
            e.inject("flagship", e.order[0], severity=-0.35, key_suffix=":shock2")
        e.step()
        if auto_approve:
            for rid, r in list(e.recommendations.items()):
                if r["status"] == "pending_approval" and not r["blocked"]:
                    e.approve(rid, "approver", "SIMULATED APPROVER (offline comparison)",
                              "Auto-approval for offline comparison only — live system always requires you.",
                              "approve")
    return e

def run_compare(cfg, variant, target):
    base = headless_run(cfg, 40, inject=None, auto_approve=True)
    scen = headless_run(cfg, 40, inject={"variant": variant, "target": target}, auto_approve=True)
    def snap(e):
        s = e.metrics_summary()
        hist = list(e.asset_hist.get(target, []))
        recs = [r for r in e.recommendations.values() if r["asset_id"] == target]
        first = min((r["tick_created"] for r in recs), default=None)
        cured = next((r["outcome"]["tick"] for r in recs if r.get("outcome") and r["outcome"].get("cov_after")
                      and r["outcome"]["cov_after"] >= 1.0), None)
        return {"min_cov": min((h["cov"] for h in hist), default=None),
                "final_cov": hist[-1]["cov"] if hist else None,
                "first_flag": first, "cured_tick": cured, "mape": s["mape"],
                "recs": len(recs), "path": [(h["tick"], h["cov"]) for h in hist]}
    return {"baseline": snap(base), "scenario": snap(scen), "target": target,
            "target_name": scen.assets[target]["name"] if target in scen.assets else target}

def run_ablation(cfg):
    rows = []
    keys = ["asset_classification", "market_intelligence", "valuation", "collateral_coverage", "review"]
    for disabled in [None] + keys:
        c = copy.deepcopy(cfg)
        if disabled:
            c["agents"][disabled] = False
        e = headless_run(c, 45, inject={"variant": "flagship"}, auto_approve=True,
                         fault=(20, 22), second_shock_at=17)
        s = e.metrics_summary()
        defects = sum(1 for r in e.recommendations.values()
                      if r.get("review", {}).get("verdict") in ("fail", "warn")
                      and any(x.startswith("VALUE_MISMATCH") for x in r.get("review", {}).get("reasons", [])))
        rows.append({"config": "FULL SYSTEM" if disabled is None else "− " + AGENT_LABEL[disabled],
                     "mape": s["mape"], "recall": s["recall"], "lead": s["lead"],
                     "calib": s["calib"], "defects_caught": defects,
                     "recs": len(e.recommendations)})
    return rows

def run_robustness(cfg):
    cases = [("Heavy missing (35%)", {"missing": 0.35}), ("Duplicate storm (25%)", {"dupes": 0.25}),
             ("Late-event storm (30%)", {"late": 0.30}),
             ("Malformed + unit storm", {"malformed": 0.15, "unit_glitch": 0.15}),
             ("Extreme noise (12%)", {"noise": 0.12}), ("Empty portfolio (n=0)", {"n_assets": 0}),
             ("Single asset (n=1)", {"n_assets": 1})]
    out = []
    for label, over in cases:
        c = copy.deepcopy(cfg)
        c.update(over)
        crashed, note = False, ""
        try:
            e = headless_run(c, 30, inject={"variant": "flagship"} if c["n_assets"] else None)
            q = e.quality
            invariant = q["rows_in"] == q["accepted"] + q["quarantined"] + q["duplicates_removed"]
            degraded = any(r["status"] in ("degraded", "error") for r in e.runs) or q["quarantined"] > 0
            note = "rows conserved ✓; quarantine={}; degraded-mode reported={}".format(
                q["quarantined"], "yes" if degraded else "n/a (clean run)")
            ok = invariant and not crashed
        except Exception as ex:
            crashed, ok, note = True, False, "CRASH: " + str(ex)[:100]
        out.append({"case": label, "no_crash": not crashed, "graceful": ok, "note": note})
    return out

# ------------------------------------------------------------- self-tests ----
def run_self_tests(cfg):
    results = []
    def rec(name, fn):
        t0 = time.perf_counter()
        try:
            ok, detail = fn()
        except Exception as ex:
            ok, detail = False, "exception: " + str(ex)[:140]
        results.append({"test": name, "status": "PASS" if ok else "FAIL",
                        "detail": detail, "ms": round((time.perf_counter() - t0) * 1000, 1)})
    small = copy.deepcopy(cfg)
    small.update({"n_assets": 8, "demo_auto": False, "console_log": False})

    def t_determinism():
        a = headless_run(small, 10, inject={"variant": "flagship"})
        b = headless_run(small, 10, inject={"variant": "flagship"})
        ha = sha([[r["value_raw"] for r in a.raw_feed], [m["mape"] for m in a.metrics_hist]])
        hb = sha([[r["value_raw"] for r in b.raw_feed], [m["mape"] for m in b.metrics_hist]])
        return ha == hb, "identical seed → identical data+metrics hash " + ha[:12]
    rec("T01 Generator determinism (same seed)", t_determinism)

    gate_eng = headless_run(small, 12, inject={"variant": "flagship"})
    rec_ids = [r for r, x in gate_eng.recommendations.items() if x["status"] == "pending_approval"]
    gate_rid = rec_ids[0] if rec_ids else None

    def t_chain_ok():
        v = Engine.verify(gate_eng.chain)
        return v["ok"], "chain of {} events verifies; tip {}".format(v["length"], gate_eng.chain[-1]["hash"][:12])
    rec("T02a Audit chain verifies (clean)", t_chain_ok)

    def t_tamper():
        d = gate_eng.tamper_drill()
        return d["detected"] and d["live_ok"], "sandbox edit detected at seq {} (exact row); live chain intact".format(d["broken_at"])
    rec("T02b Tampering detected at exact row", t_tamper)

    def t_gate():
        if gate_rid is None:
            return False, "no recommendation produced to test gate"
        try:
            gate_eng.execute_action(gate_rid)
            return False, "execution succeeded WITHOUT approval — safety violation"
        except SafetyViolation:
            return True, "unapproved execution refused (SafetyViolation) + EXECUTION_BLOCKED audited"
    rec("T03a Hard gate blocks unapproved execution", t_gate)

    def t_role():
        if gate_rid is None:
            return False, "no recommendation"
        r = gate_eng.approve(gate_rid, "viewer", "test-viewer", "x")
        return (not r["ok"]) and "PERMISSION" in r["reason"], "viewer approval denied: " + r["reason"]
    rec("T03b Viewer role cannot approve", t_role)

    def t_approve_exec():
        if gate_rid is None:
            return False, "no recommendation"
        r = gate_eng.approve(gate_rid, "approver", "test-approver", "self-test approval")
        if not r["ok"]:
            return False, r["reason"]
        for _ in range(4):
            gate_eng.step()
        st_ = gate_eng.recommendations[gate_rid]["status"]
        return st_ == "recorded", "qualified approval → executed → recorded (final state '" + st_ + "')"
    rec("T03c Qualified approval → executed & recorded", t_approve_exec)

    def t_scan():
        approved = {r["entity"] for r in gate_eng.chain if r["action"] == "APPROVAL"}
        executed = {r["entity"] for r in gate_eng.chain if r["action"] == "EXECUTED"}
        return executed.issubset(approved), "{} executed, all with prior recorded approval".format(len(executed))
    rec("T03d No execution anywhere without approval", t_scan)

    def t_inject_idem():
        e = headless_run(small, 2)
        a = e.inject("flagship")
        b = e.inject("flagship")
        return a["ok"] and not b["ok"], "second injection refused: " + b.get("reason", "")
    rec("T09a Idempotent scenario injection", t_inject_idem)

    def t_replay_idem():
        e = headless_run(small, 6, inject={"variant": "flagship"})
        n0 = len(e.recommendations)
        e._pipeline(e.last_batch)
        return len(e.recommendations) == n0, "same workflow+batch replay → cached, recommendations unchanged ({})".format(n0)
    rec("T09b Idempotent pipeline replay", t_replay_idem)

    def t_never_raise():
        e = headless_run(small, 1)
        ok = True
        for ag in e.agents.values():
            out = ag.run(None)
            ok = ok and out["status"] in ("error", "degraded") and "confidence" in out
        return ok, "all 5 agents returned structured errors on garbage input — none raised"
    rec("T04–08a Agents never raise (garbage payload)", t_never_raise)

    def t_quarantine():
        e = headless_run(small, 1)
        out = e.agents["asset_classification"].run({"rows": [
            {"obs_id": "X1", "asset_id": e.order[0], "tick_observed": 1, "received_tick": 1,
             "value_raw": "12,4O0,000", "unit": "USD", "source_file": "t.csv", "row": 1}],
            "known_ids": set(e.order), "tick": 1})
        qs = out["result"]["quarantine"]
        return len(qs) == 1 and qs[0]["reason"] == "MALFORMED_NUMERIC", "malformed row quarantined with code " + (qs[0]["reason"] if qs else "none")
    rec("T04 Classification quarantines w/ reason code", t_quarantine)

    def t_market_empty():
        e = headless_run(small, 1)
        out = e.agents["market_intelligence"].run({"pairs": [], "state": e.market_state, "tick": 1})
        return out["status"] == "degraded" and "EMPTY_GROUP" in out["reasons"], "empty group → defined degraded result, no crash"
    rec("T05 Market empty-group defined result", t_market_empty)

    def t_val_missing():
        e = headless_run(small, 1)
        view = e._view()
        aid = e.order[0]
        view[aid].update({"obs_ema": None, "last_obs_val": None, "age": 9, "last_obs_id": None})
        mkt = e.agents["market_intelligence"].run({"pairs": [], "state": e.market_state, "tick": 1})
        out = e.agents["valuation"].run({"view": view, "market": mkt["result"], "cfg": {"noise": 0.015},
                                         "ml_enabled": False, "ml_state": None, "samples": [], "tick": 1, "seed": 1})
        a = out["result"]["assets"][aid]
        return a["conf"] <= 0.45 and out["requires_human_review"], "missing data → confidence {:.2f}, human-review flag set".format(a["conf"])
    rec("T06 Valuation missing-data → low conf + review", t_val_missing)

    def t_cov_zero_loan():
        e = headless_run(small, 2)
        view = e._view()
        aid = e.order[0]
        view[aid]["loan"] = 0.0
        vals = {aid: {"est": 1e6, "lo": 9e5, "hi": 1.1e6, "sigma_rel": 0.02, "conf": 0.8, "evidence": []}}
        out = e.agents["collateral_coverage"].run({"view": {aid: view[aid]}, "valuations": vals,
                                                   "episodes": {}, "tick": 2})
        return out["result"]["assessments"][aid].get("reason") == "INVALID_LOAN", "zero loan → structured INVALID_LOAN, no crash"
    rec("T07 Coverage zero-loan guard", t_cov_zero_loan)

    def t_review_defect():
        e = headless_run(small, 24, inject={"variant": "flagship"}, fault=(20, 22), second_shock_at=18)
        caught = any(r.get("review", {}).get("verdict") in ("fail", "warn") and
                     any(x.startswith("VALUE_MISMATCH") for x in r["review"].get("reasons", []))
                     for r in e.recommendations.values())
        return caught, "seeded ×0.70 valuation defect caught by independent re-derivation vs raw"
    rec("T08a Review catches seeded defect", t_review_defect)

    def t_review_label():
        e = headless_run(small, 1)
        bad = {"id": "REC-BAD", "asset_id": e.order[0], "cov": 1.2, "type": "margin_call",
               "title": "Certified appraisal of value", "summary": "This is a certified appraisal.",
               "evidence": [{"ref": "x", "detail": "y"}]}
        out = e.agents["review"].run({"recs": [bad], "raw_rows": e.last_batch, "view": e._view()})
        v = out["result"]["verdicts"][0]
        return v["verdict"] == "fail" and "SAFETY_LABEL" in v["reasons"], "'certified appraisal' claim → FAIL SAFETY_LABEL (hard rule in code)"
    rec("T03e Estimates never labeled certified", t_review_label)

    def t_isolation():
        e = headless_run(small, 3)
        forbidden = {"true", "true_cov", "true_ep", "ground_truth", "true_value"}
        def walk(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k in forbidden:
                        return False
                    if not walk(v):
                        return False
            elif isinstance(o, list):
                for x in o:
                    if not walk(x):
                        return False
            return True
        return walk(e.last_view) and walk(e.last_batch), "agent payloads/views contain no ground-truth keys"
    rec("T16 Ground-truth label isolation", t_isolation)

    def t_upload():
        e = headless_run(small, 1)
        r1 = validate_upload("../../evil.csv.exe", b"asset_id,value\nX,1", set(e.order))
        r2 = validate_upload("ok.csv", b"asset_id,value\n" + e.order[0].encode() + b",<script>alert(1)</script>", set(e.order))
        r3 = validate_upload("pii.csv", b"asset_id,value,ssn\nX,1,123-45-6789", set(e.order))
        ok = r1["rejected"] and r2["rejected"] and r3["rejected"]
        return bool(ok), "traversal/type, active markup, and PII-suspect uploads all rejected"
    rec("T16b Hostile uploads rejected", t_upload)

    def t_flagship():
        e = headless_run(small, 14, inject={"variant": "flagship"})
        rid = next((r for r, x in e.recommendations.items()
                    if x["asset_id"] == e.order[0] and x["type"] == "margin_call"), None)
        if rid is None:
            return False, "flagship breach not detected on target"
        r = e.recommendations[rid]
        if r["cov_at_flag"] >= 1.0:
            return False, "flagged above covenant"
        ap = e.approve(rid, "approver", "regression-approver", "regression")
        if not ap["ok"]:
            return False, ap["reason"]
        for _ in range(5):
            e.step()
        out = e.recommendations[rid].get("outcome")
        ok = out and out["cov_after"] is not None and out["cov_after"] >= 1.03 and Engine.verify(e.chain)["ok"]
        return bool(ok), "detect→approve→cure: coverage {:.3f}→{:.3f}; chain verified; correct asset {}".format(
            r["cov_at_flag"], out["cov_after"] if out else -1, e.order[0])
    rec("T10 Flagship scenario regression (seeded)", t_flagship)

    def t_failure_variant():
        e = headless_run(small, 2)
        e.inject("missing", e.order[0])
        insp = None
        for _ in range(20):
            e.step()
            insp = next((r for r, x in e.recommendations.items()
                         if x["type"] == "inspection" and x["asset_id"] == e.order[0]), None)
            if insp:
                break
        if insp is None:
            return False, "data-gap recommendation not raised"
        rv = e.recommendations[insp]["review"]
        e.approve(insp, "approver", "regression-approver", "restore data")
        breach = None
        for _ in range(10):
            e.step()
            breach = next((r for r, x in e.recommendations.items()
                           if x["type"] == "margin_call" and x["asset_id"] == e.order[0]), None)
            if breach:
                break
        ok = rv.get("verdict") == "warn" and "DATA_GAP" in rv.get("reasons", []) and breach is not None
        return ok, "graceful degradation: DATA_GAP warn → inspection approved → feed restored → breach detected"
    rec("T15 Failure variant degrades gracefully", t_failure_variant)

    total_ms = sum(r["ms"] for r in results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    return results, passed, len(results), round(total_ms, 1)

# ------------------------------------------------------------- report md -----
def build_report_md(eng, tests):
    s = eng.metrics_summary()
    lines = ["# VaultIQ — Evaluation & Final Report (generated in-app)",
             "", "Seed `{}` · simulated day {} ({}) · 100% synthetic data.".format(eng.seed, eng.tick, eng.sim_date),
             "", "**Hard safety rule:** estimates are never certified appraisals; lending actions execute only after qualified human approval (enforced in code, self-tested).",
             "", "## Metrics vs targets (honest)",
             "| Metric | Target | Achieved | Naive baseline | Verdict |",
             "|---|---|---|---|---|"]
    def verdict(ok):
        return "PASS" if ok else "MISS (reported honestly)"
    mape_ok = s["mape"] is not None and s["mape"] <= TARGETS["valuation_mape"]
    lead_ok = s["lead"] is not None and s["lead"] <= TARGETS["lead_ticks"]
    fresh_ok = s["freshness"] is not None and s["freshness"] >= TARGETS["freshness"]
    calib_ok = s["calib"] is not None and TARGETS["calib_lo"] <= s["calib"] <= TARGETS["calib_hi"]
    lines += ["| Valuation error (MAPE) | ≤6% | {} | {} | {} |".format(fmt_p(s["mape"]), fmt_p(s["base_mape"]), verdict(mape_ok)),
              "| Breach detection lead | ≤2 days | {} | {} (quarterly review model) | {} |".format(
                  "n/a" if s["lead"] is None else "{:.1f}d".format(s["lead"]),
                  "{:.1f}d".format(s["base_lead"] or 10), verdict(lead_ok)),
              "| Data freshness (≤2d) | ≥90% | {} | 40% (weekly batch model) | {} |".format(fmt_p(s["freshness"]), verdict(fresh_ok)),
              "| 90% CI calibration | 85–95% | {} | n/a (baseline emits no intervals) | {} |".format(fmt_p(s["calib"]), verdict(calib_ok)),
              "", "## Self-tests ({} / {} passing, {} ms)".format(tests[1], tests[2], tests[3]),
              "| Test | Status | Detail |", "|---|---|---|"]
    for r in tests[0]:
        lines.append("| {} | {} | {} |".format(r["test"], r["status"], r["detail"]))
    lines += ["", "## Audit", "Chain length {} · verification {} · tip `{}`".format(
        len(eng.chain), "OK" if Engine.verify(eng.chain)["ok"] else "BROKEN",
        eng.chain[-1]["hash"] if eng.chain else "-"),
        "", "## Assumptions & limitations",
        "- Single-file session-scoped MVP (no external DB); audit exportable as JSON.",
        "- Synthetic world: observation-derived comps proxy, fixed FX 1.08, config haircuts/covenants.",
        "- Borrower response 3 days; severe margin calls fill 60% (escalation path).",
        "- ML = seeded numpy ridge on observations only; feature-flagged; no LLM, no paid APIs.",
        "- Calibration outside band is reported, not hidden; wide intervals noted as conservative.",
        "", "## Highest-value next improvements",
        "1. Real data import adapters + Postgres/Alembic persistence and SSO/RBAC provider.",
        "2. Certified-appraisal workflow integration (human appraiser sign-off object).",
        "3. Calibrated interval model (conformal) + richer market comps with drift monitoring."]
    return "\n".join(lines)

# ------------------------------------------------------------------- CSS -----
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{--ink:#070D19;--bg2:#0B1526;--surf:#101B31;--surf2:#0D1628;--gold:#E8B54A;--goldb:#F5C95C;--goldd:#B98A2F;
--blue:#5B9DFF;--emerald:#2FD08C;--red:#F0435C;--violet:#A78BFA;--cyan:#39C6D6;--amber:#FF9F43;
--text:#EDE7D9;--muted:#96A0B5;--line:rgba(214,166,66,.18);}
html,body,[data-testid="stApp"]{background:var(--ink)!important;}
[data-testid="stAppViewContainer"]{background:
 radial-gradient(1100px 520px at 8% -6%, rgba(232,181,74,.07), transparent 60%),
 radial-gradient(900px 480px at 96% 4%, rgba(91,157,255,.06), transparent 60%),
 radial-gradient(700px 700px at 55% 110%, rgba(167,139,250,.05), transparent 60%),
 linear-gradient(180deg,#0A1322 0%, #070D19 100%)!important; color:var(--text);}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;pointer-events:none;
 background:repeating-linear-gradient(0deg,rgba(150,160,181,.028) 0 1px,transparent 1px 44px),
 repeating-linear-gradient(90deg,rgba(150,160,181,.028) 0 1px,transparent 1px 44px);}
[data-testid="stMainBlockContainer"],[data-testid="stAppViewBlockContainer"]{padding-top:1.1rem;padding-bottom:3rem;max-width:1440px;}
header[data-testid="stHeader"]{background:transparent;}
[data-testid="stToolbar"],#MainMenu,footer{display:none!important;visibility:hidden!important;}
[data-testid="stDecoration"]{background:linear-gradient(90deg,var(--goldd),var(--gold),var(--blue),var(--violet));height:3px;}
::selection{background:rgba(232,181,74,.35);}
*{scrollbar-width:thin;scrollbar-color:var(--goldd) #0A1322;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0A1322;border-radius:8px;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,var(--goldd),var(--gold));border-radius:8px;border:2px solid #0A1322;}
::-webkit-scrollbar-thumb:hover{background:var(--goldb);}
h1,h2,h3,[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3{
 font-family:'Space Grotesk','Segoe UI',sans-serif!important;color:var(--text)!important;letter-spacing:-.01em;}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{color:#D8DEEA;font-family:'Space Grotesk','Segoe UI',sans-serif;font-size:14px;}
[data-testid="stMarkdownContainer"] a{color:var(--blue);}
[data-testid="stCaptionContainer"] p, .stCaption{color:var(--muted)!important;font-size:12px;}
[data-testid="stWidgetLabel"] p,label p{color:#AEB8CC!important;font-size:12.5px!important;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0A1424,#070D19)!important;border-right:1px solid rgba(214,166,66,.22);}
section[data-testid="stSidebar"] *{color:#C9D2E4;}
[data-testid="stSidebarUserContent"]{padding-top:.8rem;}
[data-testid="stVerticalBlock"]{gap:.85rem;}
[data-baseweb="input"],[data-baseweb="textarea"]{background:#0D1729!important;border:1px solid rgba(214,166,66,.28)!important;border-radius:10px!important;}
[data-baseweb="input"] input,[data-baseweb="textarea"] textarea{color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;font-family:'IBM Plex Mono',monospace!important;}
[data-baseweb="input"] button{color:var(--gold)!important;}
[data-baseweb="select"]>div{background:#0D1729!important;border-color:rgba(214,166,66,.28)!important;border-radius:10px!important;}
[data-baseweb="select"] span,[data-baseweb="select"] div{color:var(--text)!important;}
[data-baseweb="select"] svg{fill:#96A0B5!important;}
ul[role="listbox"]{background:#0E1830!important;border:1px solid rgba(214,166,66,.3)!important;}
li[role="option"]{color:#D5DCEA!important;background:transparent!important;}
li[role="option"]:hover{background:rgba(91,157,255,.14)!important;}
li[aria-selected="true"]{background:rgba(232,181,74,.14)!important;}
[data-baseweb="slider"] div[role="slider"]{background:var(--gold)!important;border:2px solid #0B1526!important;box-shadow:0 0 0 4px rgba(232,181,74,.22)!important;height:18px!important;width:18px!important;}
[data-baseweb="slider"]>div>div{background:linear-gradient(90deg,var(--goldd),var(--gold))!important;}
[data-baseweb="slider"]>div>div>div{background:#22304C!important;}
[data-testid="stToggle"] input:checked+div, div[role="switch"][aria-checked="true"],
[data-baseweb="checkbox"] div[aria-checked="true"]{background:var(--gold)!important;}
[data-baseweb="checkbox"] div[aria-checked="true"]>div:first-child{background:var(--gold)!important;border-color:var(--gold)!important;}
[data-baseweb="radio"] div[aria-checked="true"]>div:first-child{background:var(--gold)!important;border-color:var(--gold)!important;}
[data-baseweb="radio"] svg{fill:#0B1526!important;}
[data-testid="stBaseButton-primary"],button[kind="primary"]{background:linear-gradient(135deg,#F5C95C,#D9A441)!important;color:#131313!important;border:none!important;font-weight:600!important;border-radius:10px!important;box-shadow:0 2px 14px rgba(232,181,74,.22);}
[data-testid="stBaseButton-primary"]:hover,button[kind="primary"]:hover{transform:translateY(-1px);box-shadow:0 4px 22px rgba(242,201,92,.4);filter:brightness(1.06);}
[data-testid="stBaseButton-secondary"],button[kind="secondary"]{background:rgba(232,181,74,.06)!important;border:1px solid rgba(232,181,74,.38)!important;color:var(--goldb)!important;border-radius:10px!important;}
[data-testid="stBaseButton-secondary"]:hover,button[kind="secondary"]:hover{background:rgba(232,181,74,.15)!important;border-color:var(--gold)!important;color:var(--goldb)!important;transform:translateY(-1px);}
button:disabled{opacity:.38!important;transform:none!important;box-shadow:none!important;}
button:focus-visible,input:focus-visible{outline:2px solid var(--gold)!important;outline-offset:2px;}
[data-testid="stExpander"]{background:rgba(13,22,40,.65);border:1px solid var(--line);border-radius:12px;}
[data-testid="stExpander"] summary p{color:#C9D2E4!important;}
[data-testid="stExpander"] summary:hover p{color:var(--goldb)!important;}
[data-testid="stExpander"] summary svg{fill:#96A0B5!important;}
[data-testid="stAlert"]{background:transparent!important;border:none!important;padding:0!important;}
[data-testid="stAlertContentInfo"],[data-testid="stAlertContentSuccess"],[data-testid="stAlertContentWarning"],[data-testid="stAlertContentError"]{border-radius:12px;padding:10px 14px;border:1px solid;}
[data-testid="stAlertContentInfo"]{background:rgba(91,157,255,.09);border-color:rgba(91,157,255,.4);border-left:4px solid var(--blue);}
[data-testid="stAlertContentSuccess"]{background:rgba(47,208,140,.09);border-color:rgba(47,208,140,.4);border-left:4px solid var(--emerald);}
[data-testid="stAlertContentWarning"]{background:rgba(255,159,67,.09);border-color:rgba(255,159,67,.4);border-left:4px solid var(--amber);}
[data-testid="stAlertContentError"]{background:rgba(240,67,92,.09);border-color:rgba(240,67,92,.45);border-left:4px solid var(--red);}
[data-testid="stAlert"] p{color:#E4E9F4!important;}
[data-testid="stCode"] pre,[data-testid="stCodeBlock"] pre,pre{background:#0A1424!important;border:1px solid var(--line);border-radius:10px;}
[data-testid="stCode"] code,code{color:#CFE0F5!important;font-family:'IBM Plex Mono',monospace!important;font-size:12px!important;}
[data-testid="stProgress"] div[role="progressbar"]>div{background:linear-gradient(90deg,var(--goldd),var(--goldb))!important;}
[data-testid="stProgress"] div[role="progressbar"]{background:#1A2740!important;}
[data-testid="stFileUploaderDropzone"]{background:rgba(13,22,40,.6)!important;border:1px dashed rgba(232,181,74,.45)!important;border-radius:12px;}
[data-testid="stFileUploaderDropzone"] small{color:var(--muted)!important;}
[data-baseweb="tooltip"] div{background:#0E1830!important;color:#D5DCEA!important;border:1px solid var(--line);}
[data-testid="stSpinner"] p{color:var(--goldb)!important;}
.vkicker{font:600 10.5px 'IBM Plex Mono',monospace;letter-spacing:.22em;color:var(--gold);text-transform:uppercase;}
.vtitle{font:700 26px 'Space Grotesk',sans-serif;color:var(--text);margin:2px 0 0;}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;border:1px solid rgba(150,160,181,.25);
 font:600 10.5px 'IBM Plex Mono',monospace;color:#B9C2D6;background:rgba(13,22,40,.6);letter-spacing:.05em;}
.chip.gold{border-color:rgba(232,181,74,.5);color:var(--goldb);}
.chip.ok{border-color:rgba(47,208,140,.5);color:var(--emerald);}
.chip.bad{border-color:rgba(240,67,92,.55);color:var(--red);}
.dot{width:8px;height:8px;border-radius:50%;background:var(--emerald);animation:vpulse 1.6s infinite;}
.dot.off{background:#5E6B84;animation:none;}
@keyframes vpulse{0%{box-shadow:0 0 0 0 rgba(47,208,140,.5)}70%{box-shadow:0 0 0 9px rgba(47,208,140,0)}100%{box-shadow:0 0 0 0 rgba(47,208,140,0)}}
.banner{display:flex;align-items:center;gap:12px;background:linear-gradient(90deg,rgba(242,201,92,.10),rgba(91,157,255,.05) 60%,rgba(13,22,40,.4));
 border:1px solid rgba(242,201,92,.35);border-left:4px solid var(--goldb);border-radius:12px;padding:10px 14px;margin-bottom:10px;}
.banner p{margin:0;font:500 12.5px 'Space Grotesk',sans-serif;color:var(--text)!important;}
.banner b{color:var(--goldb);}
.kpi{position:relative;background:linear-gradient(165deg,#111D34,#0C1526);border:1px solid var(--line);border-radius:14px;padding:13px 15px 11px;overflow:hidden;}
.kpi::before{content:"";position:absolute;inset:0 0 auto 0;height:2px;background:linear-gradient(90deg,var(--gold),var(--blue),var(--violet));}
.kpi .l{font:600 9.5px 'IBM Plex Mono',monospace;letter-spacing:.16em;color:#8E99AF;text-transform:uppercase;}
.kpi .v{font:600 24px 'IBM Plex Mono',monospace;color:#F2EBDC;margin-top:6px;line-height:1.1;}
.kpi .d{font:500 11px 'IBM Plex Mono',monospace;margin-top:5px;color:var(--muted);}
.kpi .up{color:var(--emerald);} .kpi .dn{color:var(--red);} .kpi .nu{color:var(--blue);}
.b{display:inline-block;padding:2px 8px;border-radius:999px;font:600 10px 'IBM Plex Mono',monospace;letter-spacing:.07em;border:1px solid;text-transform:uppercase;}
.b.measured{color:#9CC3FF;border-color:rgba(91,157,255,.5);background:rgba(91,157,255,.1);}
.b.estimate{color:var(--goldb);border-color:rgba(232,181,74,.55);background:rgba(232,181,74,.1);}
.b.predicted{color:#C9B8FF;border-color:rgba(167,139,250,.5);background:rgba(167,139,250,.1);}
.b.missing{color:#FF8FA3;border-color:rgba(240,67,92,.55);background:rgba(240,67,92,.1);}
.b.ok{color:#7FE7BC;border-color:rgba(47,208,140,.5);background:rgba(47,208,140,.1);}
.b.warn{color:#FFC58F;border-color:rgba(255,159,67,.55);background:rgba(255,159,67,.1);}
.b.info{color:#8EDCE6;border-color:rgba(57,198,214,.5);background:rgba(57,198,214,.1);}
.b.neutral{color:#AAB4C8;border-color:rgba(150,160,181,.4);background:rgba(150,160,181,.08);}
.vscroll{max-height:380px;overflow:auto;border:1px solid var(--line);border-radius:12px;background:rgba(10,18,34,.55);}
table.vtable{width:100%;border-collapse:separate;border-spacing:0;font:12px 'Space Grotesk',sans-serif;}
.vtable th{position:sticky;top:0;background:#0F1B31;color:var(--gold);font:600 10px 'IBM Plex Mono',monospace;letter-spacing:.12em;
 text-transform:uppercase;padding:9px 10px;border-bottom:1px solid rgba(214,166,66,.35);text-align:left;z-index:2;}
.vtable td{padding:7px 10px;border-bottom:1px solid rgba(150,160,181,.09);color:#D8DEEA;vertical-align:middle;}
.vtable tr:hover td{background:rgba(91,157,255,.05);}
.vtable .num{font-family:'IBM Plex Mono',monospace;text-align:right;}
.feed{max-height:330px;overflow:auto;padding-right:4px;}
.fi{display:flex;gap:10px;padding:8px 10px;border-left:2px solid var(--tone,#5B9DFF);background:rgba(13,22,40,.55);border-radius:8px;margin-bottom:6px;}
.fi:first-child{animation:vfade .5s ease;box-shadow:0 0 14px rgba(232,181,74,.08);}
@keyframes vfade{from{opacity:0;transform:translateY(-4px)}to{opacity:1;transform:none}}
.fi .t{color:#7E8AA3;font:600 10px 'IBM Plex Mono',monospace;min-width:46px;padding-top:2px;}
.fi .x{color:#D8DEEA;font:400 12px 'Space Grotesk',sans-serif;line-height:1.4;}
.phases{display:flex;gap:8px;margin:2px 0 6px;}
.ph{flex:1;padding:8px 10px;border-radius:10px;border:1px solid rgba(150,160,181,.16);background:rgba(13,22,40,.5);
 color:#8E99AF;font:600 10px 'IBM Plex Mono',monospace;letter-spacing:.09em;text-align:center;}
.ph.on{border-color:rgba(242,201,92,.65);color:var(--goldb);background:linear-gradient(160deg,rgba(242,201,92,.13),rgba(13,22,40,.6));box-shadow:0 0 18px rgba(242,201,92,.14);}
.ph.done{color:var(--emerald);border-color:rgba(47,208,140,.35);}
.cap{font:400 13px 'Space Grotesk',sans-serif;color:#C9D2E4;background:rgba(13,22,40,.5);border:1px solid var(--line);border-radius:10px;padding:9px 13px;}
.cap b{color:var(--goldb);}
.rec{background:linear-gradient(165deg,#121F38,#0C1526);border:1px solid rgba(214,166,66,.24);border-left:4px solid var(--sev,#E8B54A);border-radius:14px;padding:13px 16px;margin-bottom:6px;}
.rec .rt{font:600 15.5px 'Space Grotesk',sans-serif;color:var(--text);}
.rec .rs{font:400 12.5px 'Space Grotesk',sans-serif;color:#B9C2D6;margin-top:4px;line-height:1.45;}
.rec .rn{font:600 19px 'IBM Plex Mono',monospace;color:#F2EBDC;}
.rec .rl{font:600 9px 'IBM Plex Mono',monospace;color:#8E99AF;letter-spacing:.14em;text-transform:uppercase;}
.agc{background:rgba(13,22,40,.6);border:1px solid var(--line);border-radius:12px;padding:10px 12px;}
.agc .n{font:600 11.5px 'Space Grotesk',sans-serif;color:var(--text);}
.agc .m{font:500 10.5px 'IBM Plex Mono',monospace;color:var(--muted);margin-top:4px;}
.empty{padding:26px;text-align:center;border:1px dashed rgba(214,166,66,.35);border-radius:14px;color:#8E99AF;background:rgba(13,22,40,.4);
 font:400 13px 'Space Grotesk',sans-serif;}
.empty b{color:var(--goldb);display:block;font-size:15px;margin-bottom:4px;}
hr.vhr{border:none;height:1px;background:linear-gradient(90deg,rgba(214,166,66,.45),rgba(91,157,255,.18),transparent);margin:12px 0;}
.chainlink{display:inline-flex;align-items:center;gap:6px;background:rgba(13,22,40,.65);border:1px solid rgba(47,208,140,.3);
 border-radius:8px;padding:5px 9px;margin:3px;font:600 10px 'IBM Plex Mono',monospace;color:#9FD9BF;}
.brandwrap{display:flex;align-items:center;gap:10px;margin-bottom:2px;}
.brandname{font:700 19px 'Space Grotesk',sans-serif;color:var(--text);letter-spacing:.01em;}
.brandsub{font:600 8.5px 'IBM Plex Mono',monospace;color:var(--gold);letter-spacing:.24em;}
</style>
"""

# ------------------------------------------------------------ html helpers ---
class Safe(str):
    pass

def cell(x):
    return str(x) if isinstance(x, Safe) else escape(str(x))

def badge(text, kind):
    return Safe('<span class="b {}">{}</span>'.format(kind, escape(text)))

def num(s):
    return (Safe(escape(str(s))),)

def vtable(headers, rows, max_h=380):
    if not rows:
        return '<div class="empty"><b>No rows</b>Nothing to display for the current filters.</div>'
    th = "".join("<th>{}</th>".format(escape(h)) for h in headers)
    trs = []
    for r in rows:
        tds = "".join('<td class="{}">{}</td>'.format("num" if isinstance(c, tuple) else "", cell(c[0] if isinstance(c, tuple) else c)) for c in r)
        trs.append("<tr>{}</tr>".format(tds))
    return '<div class="vscroll" style="max-height:{}px"><table class="vtable"><thead><tr>{}</tr></thead><tbody>{}</tbody></table></div>'.format(
        max_h, th, "".join(trs))

def kpi(label, value, sub="", tone=""):
    return '<div class="kpi"><div class="l">{}</div><div class="v">{}</div><div class="d {}">{}</div></div>'.format(
        escape(label), escape(value), tone, sub)

def feed_html(items):
    if not items:
        return '<div class="empty"><b>Feed warming up</b>Events will appear as the simulation advances.</div>'
    out = []
    for it in items:
        col = KIND_COL.get(it["kind"], C["blue"])
        out.append('<div class="fi" style="--tone:{}"><div class="t">D{}</div><div class="x">{}</div></div>'.format(
            col, it["tick"], escape(it["text"])))
    return '<div class="feed">{}</div>'.format("".join(out))

def brand_svg(size=34):
    return ('<svg width="{s}" height="{s}" viewBox="0 0 48 48" fill="none">'
            '<circle cx="24" cy="24" r="20" stroke="#E8B54A" stroke-width="2.4"/>'
            '<circle cx="24" cy="24" r="8.5" stroke="#F5C95C" stroke-width="2"/>'
            '<path d="M24 4v7M24 37v7M4 24h7M37 24h7M9.9 9.9l5 5M33.1 33.1l5 5M38.1 9.9l-5 5M14.9 33.1l-5 5" stroke="#B98A2F" stroke-width="2.2" stroke-linecap="round"/>'
            '<circle cx="24" cy="24" r="2.6" fill="#F5C95C"/></svg>').format(s=size)

BRAND = ('<div class="brandwrap">{}<div><div class="brandname">VaultIQ</div>'
         '<div class="brandsub">COLLATERAL INTELLIGENCE · SIM MVP</div></div></div>').format(brand_svg())

# ----------------------------------------------------------- session / shell -
def ENG():
    return st.session_state.engine

def CFG():
    return st.session_state.cfg

def role():
    return st.session_state.get("role_sel", "Approver")

def can(action):
    return role() in PERMS[action]

def engine_reset(new_cfg=None):
    if new_cfg is not None:
        st.session_state.cfg = new_cfg
    st.session_state.engine = Engine(st.session_state.cfg)
    st.session_state.last_step = 0.0
    for k in list(st.session_state.keys()):
        if k.startswith("_cache_") or k in ("_verify", "_drill", "_import_report", "_import_seen", "_gate_demo"):
            st.session_state.pop(k, None)

def init_session():
    if "engine" in st.session_state:
        return
    st.session_state.cfg = copy.deepcopy(DEF_CFG)
    st.session_state.role_sel = "Approver"
    st.session_state.nav_radio = "🏛️ Overview"
    st.session_state.live_tgl = True
    st.session_state.speed_sel = DEF_SPEED
    st.session_state.lab_seed = DEF_CFG["seed"]
    st.session_state.lab_n = DEF_CFG["n_assets"]
    st.session_state.last_step = 0.0
    with st.spinner("Priming seeded world & running safety self-tests…"):
        st.session_state.engine = Engine(st.session_state.cfg)
        st.session_state._selftests = run_self_tests(st.session_state.cfg)

def apply_pending():
    p = st.session_state.pop("_pending", None)
    if not p:
        return
    if "nav" in p:
        st.session_state.nav_radio = p["nav"]
    if "rebuild" in p:
        cfg = copy.deepcopy(st.session_state.cfg)
        cfg["seed"] = int(p.get("seed", cfg["seed"]))
        cfg["n_assets"] = int(p.get("n", cfg["n_assets"]))
        st.session_state.lab_seed = cfg["seed"]
        st.session_state.lab_n = cfg["n_assets"]
        engine_reset(cfg)

def goto(page):
    st.session_state._pending = {"nav": page}
    rerun_app()

def tick_engine():
    if st.session_state.get("live_tgl", True):
        iv = SPEEDS.get(st.session_state.get("speed_sel", DEF_SPEED), 1.0)
        now = time.monotonic()
        if now - st.session_state.get("last_step", 0.0) >= iv:
            ENG().step()
            st.session_state.last_step = now

PAGES = ["🏛️ Overview", "🗂️ Data & Provenance", "🤖 Agent Activity", "🧪 Scenario Lab",
         "✅ Recommendations & Approvals", "📊 Evaluation", "⛓️ Audit & Governance"]

def sidebar():
    with st.sidebar:
        st.markdown(BRAND, unsafe_allow_html=True)
        st.markdown('<hr class="vhr">', unsafe_allow_html=True)
        st.selectbox("Acting role", ROLES, key="role_sel",
                     help="Approvals require Approver/Admin. Chain verify & tamper drill require Admin.")
        st.caption(USERS[role()])
        st.radio("Navigation", PAGES, key="nav_radio", label_visibility="collapsed")
        st.markdown('<hr class="vhr">', unsafe_allow_html=True)
        ui_toggle("Live simulation", key="live_tgl", help="Auto-advances simulated business days.")
        st.selectbox("Clock speed", list(SPEEDS.keys()), key="speed_sel")
        c1, c2 = st.columns(2)
        with c1:
            if ui_button("▶ Step", key="sb_step", full=True):
                ENG().step()
                st.session_state.last_step = time.monotonic()
        with c2:
            if ui_button("↺ Reset", key="sb_reset", full=True, help="Rebuild the world from the current seed & knobs."):
                engine_reset()
                rerun_app()
        if ENG().breaker["open"]:
            if ui_button("⚡ Reset circuit breaker", key="sb_breaker", full=True):
                ENG().reset_breaker()
        st.markdown('<hr class="vhr">', unsafe_allow_html=True)
        st.caption("Seed `{}` · {} assets · CPU-only · no API keys · 100% synthetic. "
                   "Estimates are never certified appraisals.".format(CFG()["seed"], CFG()["n_assets"]))

BANNER = ('<div class="banner"><div style="font-size:17px">🛡️</div><p><b>DECISION SUPPORT · 100% SYNTHETIC DATA.</b> '
          'All values are model estimates — <b>not certified appraisals</b>. Lending actions execute only after '
          '<b>qualified human approval</b> (enforced in code, self-tested, hash-chain audited).</p></div>')

def header_strip(title, kicker):
    e = ENG()
    live = st.session_state.get("live_tgl", True)
    tests = st.session_state.get("_selftests")
    tchip = ""
    if tests:
        ok = tests[1] == tests[2]
        tchip = '<span class="chip {}">SELF-TESTS {}/{}</span>'.format("ok" if ok else "bad", tests[1], tests[2])
    st.markdown(
        '<div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:8px">'
        '<div><div class="vkicker">{}</div><div class="vtitle">{}</div></div>'
        '<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">'
        '<span class="chip"><span class="dot {}"></span>{}</span>'
        '<span class="chip gold">SIM DAY {} · {}</span>'
        '<span class="chip">WF-{}-{}</span>'
        '<span class="chip">engine {} /day</span>{}</div></div>'.format(
            escape(kicker), escape(title), "" if live else "off",
            "LIVE" if live else "PAUSED", e.tick, e.sim_date.strftime("%a %d %b %Y"),
            e.seed, e.tick, fmt_ms(e.last_step_ms), tchip), unsafe_allow_html=True)

def demo_phase(e):
    inj = e.injections.get("flagship:" + (e.order[0] if e.order else ""))
    rec = next((r for r in e.recommendations.values() if r["type"] == "margin_call"
                and r["asset_id"] == (e.order[0] if e.order else "")), None)
    if inj is None:
        return (0 if e.tick < 6 else 1), None
    if rec is None:
        return 2, None
    if rec["status"] == "pending_approval":
        return 3, rec
    if rec["status"] in ("approved",):
        return 3, rec
    if rec.get("outcome"):
        return 4, rec
    return 3, rec

PHASES = ["1 · PROBLEM", "2 · AGENTS", "3 · TRIGGER", "4 · HUMAN DECISION", "5 · RESULT"]
CAPTIONS = [
    "<b>The problem:</b> stale collateral reviews hide coverage shortfalls until quarterly checkpoints — losses surface late and cure options shrink. Watch the live book below.",
    "<b>The agents:</b> five specialists classify raw feeds, read the market, estimate values with intervals, test covenant coverage, and independently re-derive the math. Nothing executes on its own.",
    "<b>The trigger:</b> a pledged property's estimated value is declining (injected disturbance). Early-warning probability is rising — detection should land within days, not quarters.",
    "<b>Your decision:</b> a recommendation is waiting at the approval gate. Open it, inspect evidence & alternatives, then approve or reject as the qualified human. The system will not act without you.",
    "<b>The result:</b> approved action executed in simulation — before/after coverage improved and every step is in the hash-chained audit trail. All data remains synthetic.",
]

def demo_strip():
    e = ENG()
    if not CFG().get("demo_auto"):
        return
    idx, rec = demo_phase(e)
    cells = []
    for i, p in enumerate(PHASES):
        cls = "ph on" if i == idx else ("ph done" if i < idx else "ph")
        cells.append('<div class="{}">{}</div>'.format(cls, p))
    st.markdown('<div class="phases">{}</div>'.format("".join(cells)), unsafe_allow_html=True)
    cap = CAPTIONS[idx]
    if idx == 3 and rec and rec["status"] == "approved":
        cap = "<b>Approved.</b> Simulated borrower response settles in {} day(s). Execution remains gated on the recorded approval.".format(
            max(0, (rec["execute_at"] or e.tick) - e.tick))
    st.markdown('<div class="cap">{} </div>'.format(cap), unsafe_allow_html=True)
    c1, c2, _ = st.columns([1.2, 1.2, 3])
    with c1:
        if idx == 3 and rec and rec["status"] == "pending_approval":
            if ui_button("Open approval queue →", key="demo_open", primary=True):
                goto("✅ Recommendations & Approvals")
    with c2:
        if idx == 4:
            if ui_button("↺ Replay from seed", key="demo_replay"):
                engine_reset()
                rerun_app()

# ------------------------------------------------------------------ pages ----
def page_overview():
    e = ENG()
    header_strip("Portfolio Command", "OVERVIEW · LIVE COLLATERAL BOOK")
    demo_strip()
    h = list(e.metrics_hist)
    cur = h[-1] if h else None
    prev = h[-2] if len(h) > 2 else None
    def delta(c, p, fmt, inv=False):
        if c is None or p is None:
            return "", ""
        d = c - p
        if abs(d) < 1e-12:
            return "nu", "· steady"
        good = (d < 0) if inv else (d > 0)
        return ("up" if good else "dn"), ("▲ " if d > 0 else "▼ ") + fmt(abs(d))
    cards = []
    t, s = delta(cur["exposure"] if cur else None, prev["exposure"] if prev else None, fmt_m)
    cards.append(kpi("Loan exposure", fmt_m(cur["exposure"] if cur else None), s or "sum of pledged loans", t))
    t, s = delta(cur["adj"] if cur else None, prev["adj"] if prev else None, fmt_m)
    cards.append(kpi("Adjusted collateral · EST", fmt_m(cur["adj"] if cur else None), s or "haircut-applied estimates", t))
    t, s = delta(cur["wcov"] if cur else None, prev["wcov"] if prev else None, lambda v: "{:.3f}×".format(v))
    cards.append(kpi("Weighted coverage", fmt_x(cur["wcov"] if cur else None), s or "covenant ≥ 1.000×", t))
    nb = cur["breaches"] if cur else 0
    pb = prev["breaches"] if prev else 0
    cards.append(kpi("Active breaches", str(nb), ("▲ new" if nb > pb else ("▼ cured" if nb < pb else "· steady")),
                     "dn" if nb > pb else ("up" if nb < pb else "nu")))
    cards.append(kpi("Pending approvals", str(cur["pending"] if cur else 0), "human gate queue", "nu"))
    t, s = delta(cur["freshness"] if cur else None, prev["freshness"] if prev else None, fmt_p)
    cards.append(kpi("Data freshness ≤2d", fmt_p(cur["freshness"] if cur else None), s or "SLA target ≥ 90%", t))
    cols = st.columns(6)
    for c, html_ in zip(cols, cards):
        c.markdown(html_, unsafe_allow_html=True)
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    if len(h) >= 2:
        fig = base_fig(330, "Portfolio collateral vs loan exposure", "simulated business day", "USD millions")
        xs = [r["tick"] for r in h]
        fig.add_trace(go.Scatter(x=xs, y=[r["exposure"] / 1e6 for r in h], name="Loan exposure (measured)",
                                 line=dict(color=C["red"], width=2)))
        fig.add_trace(go.Scatter(x=xs, y=[r["adj"] / 1e6 for r in h], name="Adjusted collateral (ESTIMATE)",
                                 line=dict(color=C["gold"], width=2.6), fill="tonexty",
                                 fillcolor="rgba(232,181,74,.10)"))
        run_start = None
        for i, r in enumerate(h):
            breach = r["adj"] < r["exposure"]
            if breach and run_start is None:
                run_start = r["tick"]
            if (not breach or i == len(h) - 1) and run_start is not None:
                vrect_range(fig, run_start - 0.5, r["tick"] + 0.5, "rgba(240,67,92,.09)")
                run_start = None
        show_fig(fig)
    else:
        st.markdown('<div class="empty"><b>Warming up</b>Live charts appear after the first simulated days.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.35, 1])
    with c1:
        fig = base_fig(268, "Observation-derived market indices (t₀ = 100)", "simulated business day", "index points")
        for cls in CLASSES:
            path = []
            for d in e.decisions:
                if d["agent"] != "market_intelligence":
                    continue
                cls_map = d.get("result", {}).get("classes", {})
                if isinstance(cls_map, dict) and isinstance(cls_map.get(cls), dict):
                    path.append(cls_map[cls].get("index", 1.0))
            ys = [100.0] + [p * 100 for p in path][-80:]
            fig.add_trace(go.Scatter(x=list(range(len(ys))), y=ys, name=CM[cls]["label"],
                                     line=dict(color=CM[cls]["col"], width=2)))
        show_fig(fig)
    with c2:
        st.markdown('<div class="vkicker">LIVE EVENT FEED</div>', unsafe_allow_html=True)
        st.markdown(feed_html(list(e.feed)[:10]), unsafe_allow_html=True)
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    st.markdown('<div class="vkicker">AGENT FLEET · LAST RUN</div>', unsafe_allow_html=True)
    cols = st.columns(5)
    for col, key in zip(cols, ["asset_classification", "market_intelligence", "valuation", "collateral_coverage", "review"]):
        out = e.last_outs.get(key)
        enabled = CFG()["agents"][key]
        if out is None:
            status, conf, ms = "idle", None, None
        else:
            status, conf, ms = out["status"], out["confidence"], out["ms"]
        dot = {"ok": C["emerald"], "degraded": C["amber"], "error": C["red"]}.get(status, C["faint"])
        if not enabled:
            dot = C["faint"]
        col.markdown('<div class="agc"><div class="n"><span style="color:{}">●</span> {}</div>'
                     '<div class="m">{} · conf {} · {}</div></div>'.format(
                         dot, AGENT_LABEL[key], (status if enabled else "disabled (ablation)"),
                         "—" if conf is None else "{:.2f}".format(conf), fmt_ms(ms)), unsafe_allow_html=True)
    _, rec = demo_phase(e)
    if rec and rec.get("outcome"):
        o = rec["outcome"]
        st.markdown('<hr class="vhr">', unsafe_allow_html=True)
        st.markdown('<div class="vkicker">DEMO OUTCOME · BEFORE → AFTER</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(kpi("Coverage at flag", fmt_x(o["cov_before"]), "covenant 1.000×", "dn"), unsafe_allow_html=True)
        c2.markdown(kpi("Coverage after action", fmt_x(o["cov_after"]) if o["cov_after"] is not None else "data restored",
                        o["note"][:64], "up"), unsafe_allow_html=True)
        c3.markdown(kpi("Approved amount", fmt_m(o["amount"]), "executed day {}".format(o["tick"]), "nu"), unsafe_allow_html=True)
        c4.markdown(kpi("Audit events", str(len(e.chain)), "hash-chain verified in-app", "nu"), unsafe_allow_html=True)
        if ui_button("Inspect the audit trail →", key="ov_audit"):
            goto("⛓️ Audit & Governance")

def page_data():
    e = ENG()
    header_strip("Data & Provenance", "MEASURED vs ESTIMATED vs PREDICTED · EVERY NUMBER HAS A SOURCE")
    q = e.quality
    cols = st.columns(6)
    for col, (l, v) in zip(cols, [("Rows ingested", q["rows_in"]), ("Accepted", q["accepted"]),
                                  ("Quarantined", q["quarantined"]), ("Duplicates removed", q["duplicates_removed"]),
                                  ("Units normalized", q["unit_normalized"]), ("Late records", q["late_records"])]):
        col.markdown(kpi(l, "{:,}".format(v), "cumulative feed counters"), unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.3])
    with c1:
        fig = base_fig(262, "Feed disposition (all ticks)", None, None)
        vals = [q["accepted"], q["quarantined"], q["duplicates_removed"], q["unit_normalized"], q["late_records"]]
        labs = ["Accepted", "Quarantined", "Exact dupes removed", "Unit-normalized", "Late (stale)"]
        fig.add_trace(go.Pie(labels=labs, values=[max(v, 0) for v in vals], hole=0.62,
                             marker=dict(colors=[C["emerald"], C["red"], C["violet"], C["cyan"], C["amber"]]),
                             textinfo="label+percent", textfont=dict(size=10)))
        fig.update_layout(showlegend=False, annotations=[dict(text="{:,}<br>rows".format(q["rows_in"]),
                                                              showarrow=False, font=dict(size=14, color=C["text"]))])
        show_fig(fig)
    with c2:
        ages = [e.tick - e.assets[a]["last_obs_tick"] for a in e.order]
        fig = base_fig(262, "Observation age per asset (freshness SLA ≤ 2 days)", "age (simulated days)", "assets")
        fig.add_trace(go.Histogram(x=ages, xbins=dict(size=1), marker_color=C["blue"],
                                   hovertemplate="age %{x}d: %{y} assets<extra></extra>"))
        vline_annot(fig, 2.5, C["gold"], "dash", "SLA 2d")
        show_fig(fig)
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    st.markdown('<div class="vkicker">COLLATERAL REGISTER · PROVENANCE BADGES</div>', unsafe_allow_html=True)
    sort_by = st.selectbox("Sort register by", ["Coverage (low first)", "Loan size", "Data age", "Asset ID"], key="dt_sort")
    rows = []
    items = list(e.order)
    if sort_by == "Coverage (low first)":
        items.sort(key=lambda a: e.assets[a]["cov"] or 9)
    elif sort_by == "Loan size":
        items.sort(key=lambda a: -e.assets[a]["loan"])
    elif sort_by == "Data age":
        items.sort(key=lambda a: -(e.tick - e.assets[a]["last_obs_tick"]))
    for aid in items:
        a = e.assets[aid]
        age = e.tick - a["last_obs_tick"]
        vals = e.last_outs.get("valuation", {}).get("result", {}).get("assets", {}).get(aid, {})
        cov = a["cov"]
        stat = badge("BREACH", "missing") if (cov or 9) < 1 else (badge("WATCH", "warn") if (cov or 9) < WARN_COV else badge("OK", "ok"))
        obs_cell = Safe('{} <span class="b measured">MEASURED</span>'.format(fmt_m(a["last_obs_val"]))) if a["last_obs_val"] else badge("MISSING", "missing")
        rows.append([Safe("<b>{}</b><br><span style='color:#8E99AF;font-size:11px'>{}</span>".format(escape(a["id"]), escape(a["name"]))),
                     CM[a["cls"]]["label"], a["region"],
                     num(fmt_m(a["certified"])), obs_cell,
                     Safe('{} <span class="b estimate">ESTIMATE</span>'.format(fmt_m(a["est"]))),
                     Safe('{} <span class="b predicted">PREDICTED</span>'.format(fmt_m(vals.get("forecast_next")))),
                     num(fmt_m(a["loan"])), num(fmt_x(cov)), num("{}d".format(age)), stat,
                     Safe("<span style='font-family:IBM Plex Mono;font-size:10.5px;color:#8E99AF'>{}:day {}</span>".format(
                         escape(a["source_file"]), (a["accepted_hist"][-1][0] if a["accepted_hist"] else 0)))])
    st.markdown(vtable(["Asset", "Class", "Region", "Certified (historical)", "Latest obs", "Current value",
                        "Next-day forecast", "Loan", "Coverage", "Age", "Status", "Source"], rows, 420), unsafe_allow_html=True)
    st.caption("Certified column = historical appraisal at origination (user-entered record). Current value = model ESTIMATE. Forecast = PREDICTED. Badges are enforced by the Review agent.")
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown('<div class="vkicker">PROVENANCE DRILL-DOWN</div>', unsafe_allow_html=True)
        sel = st.selectbox("Trace an asset", e.order, key="dt_prov")
        a = e.assets[sel]
        vals = e.last_outs.get("valuation", {}).get("result", {}).get("assets", {}).get(sel, {})
        chain_txt = ("RAW row → Classification (normalize/dedupe/quarantine) → Market proxy index → "
                     "Valuation blend + 90% CI → Coverage covenant test → independent Review re-derivation")
        st.markdown('<div class="cap">{}</div>'.format(escape(chain_txt)), unsafe_allow_html=True)
        st.code(json.dumps({
            "latest_raw": next((r for r in reversed(e.raw_feed) if r["asset_id"] == sel), None),
            "normalized": {"value_usd": a["last_obs_val"], "tick": a["last_obs_tick"], "obs_id": a["last_obs_id"],
                           "field_conf": a["last_obs_conf"]},
            "estimate": {"est": round(a["est"], 2), "ci90": [round(a["lo"], 2), round(a["hi"], 2)],
                         "method": vals.get("method"), "label": "MODEL_ESTIMATE_NOT_CERTIFIED_APPRAISAL"},
            "coverage": {"loan": a["loan"], "haircut": a["hc"], "addl_collateral": a["addl"], "cov": a["cov"]},
        }, indent=1, default=str), language=None)
    with c2:
        st.markdown('<div class="vkicker">EXPOSURE TREEMAP · USD MILLIONS</div>', unsafe_allow_html=True)
        labels, parents, values, colors = ["Portfolio"], [""], [sum(e.assets[x]["loan"] for x in e.order) / 1e6], ["#101B31"]
        for cls in CLASSES:
            ids = [x for x in e.order if e.assets[x]["cls"] == cls]
            if not ids:
                continue
            labels.append(CM[cls]["label"]); parents.append("Portfolio")
            values.append(sum(e.assets[x]["loan"] for x in ids) / 1e6); colors.append(CM[cls]["col"])
            for x in ids:
                labels.append(x); parents.append(CM[cls]["label"])
                values.append(e.assets[x]["loan"] / 1e6); colors.append(CM[cls]["col"])
        fig = base_fig(300)
        fig.add_trace(go.Treemap(labels=labels, parents=parents, values=values, branchvalues="total",
                                 marker=dict(colors=colors, line=dict(color="#0B1526", width=1.4)),
                                 texttemplate="%{label}<br>$%{value:.1f}M", textfont=dict(size=11)))
        show_fig(fig)
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    st.markdown('<div class="vkicker">QUARANTINE · NOTHING DROPPED SILENTLY</div>', unsafe_allow_html=True)
    qrows = [[num(qq["tick"]), qq.get("obs_id", "?"), badge(qq["reason"], "missing"),
              Safe("<span style='font-family:IBM Plex Mono'>{}</span>".format(escape(str(qq.get("raw"))))),
              "{}:row {}".format(qq.get("file", "?"), qq.get("row", "?"))] for qq in list(e.quarantine)[-40:][::-1]]
    st.markdown(vtable(["Day", "Record", "Reason code", "Raw value", "Source location"], qrows, 240), unsafe_allow_html=True)
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown('<div class="vkicker">IMPORT OBSERVATIONS (CSV / JSON · ≤2MB)</div>', unsafe_allow_html=True)
        up = st.file_uploader("Columns: asset_id, value [, unit, tick_observed]. Synthetic only — PII-suspect files are rejected.",
                              type=["csv", "json"], key="dt_upload")
        if up is not None:
            fid = up.name + ":" + str(up.size)
            if st.session_state.get("_import_seen") != fid:
                rep = validate_upload(up.name, up.getvalue(), set(e.order))
                st.session_state._import_seen = fid
                st.session_state._import_report = rep
                if not rep["rejected"] and rep["accepted"]:
                    for r in rep["accepted"]:
                        r["received_tick"] = e.tick + 1
                        r["tick_observed"] = e.tick + 1
                    e.ingest_manual(rep["accepted"])
                    e.audit("user:" + role(), "DATA_IMPORT", rep["file"],
                            {"accepted": len(rep["accepted"]), "quarantined": len(rep["quarantine"])})
                rerun_frag()
        rep = st.session_state.get("_import_report")
        if rep:
            if rep["rejected"]:
                st.error("Upload rejected — " + rep["rejected"])
            else:
                st.success("Import accepted: {} rows queued for next day's classification · {} quarantined.".format(
                    len(rep["accepted"]), len(rep["quarantine"])))
                if rep["quarantine"]:
                    st.markdown(vtable(["Row", "Reason", "Raw"],
                                       [[num(q["row"]), badge(q["reason"], "missing"), escape(str(q.get("raw")))] for q in rep["quarantine"]], 160),
                                unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="vkicker">EXPORT FIXTURES</div>', unsafe_allow_html=True)
        ui_download("⬇ Observations CSV (raw, unchanged)", e.obs_csv(), "vaultiq_observations.csv", "text/csv", key="dt_dl1")
        ui_download("⬇ Scenario config JSON", e.scenario_json(), "vaultiq_scenario.json", "application/json", key="dt_dl2")
        st.caption("Raw inputs are preserved unchanged; corrections would be new versions referencing the original (append-only philosophy).")

def page_agents():
    e = ENG()
    header_strip("Agent Activity", "FIVE SPECIALISTS · TYPED CONTRACTS · EVIDENCE ON EVERY OUTPUT")
    runs = list(e.runs)
    c1, c2 = st.columns(2)
    with c1:
        fig = base_fig(258, "Execution time per run (time budget 2,000 ms)", "run sequence", "milliseconds")
        for key in AGENT_LABEL:
            rr = [r for r in runs if r["agent"] == key][-60:]
            fig.add_trace(go.Scatter(x=list(range(len(rr))), y=[r["ms"] for r in rr], name=AGENT_LABEL[key],
                                     mode="lines", line=dict(width=1.8)))
        show_fig(fig)
    with c2:
        fig = base_fig(258, "Reported confidence per run", "run sequence", "confidence (0–1)")
        for key in AGENT_LABEL:
            rr = [r for r in runs if r["agent"] == key][-60:]
            fig.add_trace(go.Scatter(x=list(range(len(rr))), y=[r["conf"] for r in rr], name=AGENT_LABEL[key],
                                     mode="lines", line=dict(width=1.8)))
        hline_annot(fig, 0.6, C["amber"], "dot", "weak-evidence threshold 0.60")
        show_fig(fig)
    st.markdown('<div class="vkicker">WORKFLOW STATE MACHINE · RECOMMENDATION LIFECYCLE</div>', unsafe_allow_html=True)
    counts = {}
    for r in e.recommendations.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    order = ["pending_approval", "approved", "executed", "recorded", "rejected", "expired_resolved"]
    chips = []
    for sname in order:
        n = counts.get(sname, 0)
        chips.append('<span class="chip {}">{} · {}</span>'.format("gold" if sname == "pending_approval" and n else "", sname.upper(), n))
    st.markdown('<div style="display:flex;gap:6px;flex-wrap:wrap">{}<span class="chip">ingested → validated → analyzed → recommended → gate → recorded</span></div>'.format("".join(chips)), unsafe_allow_html=True)
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    st.markdown('<div class="vkicker">LATEST OUTPUT · FULL CONTRACT PER AGENT</div>', unsafe_allow_html=True)
    for key in AGENT_LABEL:
        out = e.last_outs.get(key)
        with st.expander("{} — {} · confidence {}".format(
                AGENT_LABEL[key], out["status"] if out else "idle",
                "{:.2f}".format(out["confidence"]) if out else "—"), expanded=(key == "review")):
            if out is None:
                st.markdown('<div class="empty"><b>No run yet</b>Advance the simulation.</div>', unsafe_allow_html=True)
                continue
            st.progress(out["confidence"])
            meta = ("next action: `{}` · requires_human_review: `{}` · input hash `{}` · {} · reasons: {}".format(
                out["next_action"], out["requires_human_review"], out["input_hash"], fmt_ms(out["ms"]),
                ", ".join(out["reasons"]) or "none"))
            st.caption(meta)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Evidence references**")
                st.code(json.dumps(out["evidence"][:10], indent=1, default=str), language=None)
                st.markdown("**Assumptions**")
                for a_ in out["assumptions"]:
                    st.markdown("- " + a_)
            with c2:
                st.markdown("**Limitations**")
                for l_ in out["limitations"]:
                    st.markdown("- " + l_)
                st.markdown("**Result (typed payload, truncated keys)**")
                res = out["result"]
                slim = {}
                for k, v in res.items():
                    if isinstance(v, dict) and len(v) > 6:
                        slim[k] = dict(list(v.items())[:3])
                        slim[k]["…"] = "{} entries total".format(len(v))
                    elif isinstance(v, list) and len(v) > 6:
                        slim[k] = v[:3] + ["… {} total".format(len(v))]
                    else:
                        slim[k] = v
                st.code(json.dumps(slim, indent=1, default=str), language=None)
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    st.markdown('<div class="vkicker">CONTESTED ITEMS · BOTH EVIDENCE SETS, NEVER AVERAGED</div>', unsafe_allow_html=True)
    contested = [r for r in e.recommendations.values() if r.get("contested") or r.get("blocked")]
    if not contested:
        st.markdown('<div class="empty"><b>No conflicts</b>Valuation and independent Review currently agree within tolerance (6%).</div>', unsafe_allow_html=True)
    for r in contested:
        rv = r.get("review", {})
        st.markdown('<div class="rec" style="--sev:{}"><div class="rt">{} · {}</div>'
                    '<div class="rs">Producer coverage {:.3f}× vs Review re-derived {} (Δ {}). Verdict <b>{}</b> — {}</div></div>'.format(
                        C["red"] if r.get("blocked") else C["amber"], escape(r["id"]), escape(r["title"]),
                        r["cov"], "n/a" if rv.get("rederived") is None else fmt_x(rv["rederived"]),
                        fmt_p(rv.get("diff") or 0), rv.get("verdict", "?").upper(),
                        ", ".join(rv.get("reasons", []))), unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            with st.expander("Producing chain evidence · " + r["id"]):
                st.code(json.dumps(r["evidence"], indent=1, default=str), language=None)
        with c2:
            with st.expander("Independent review evidence · " + r["id"]):
                st.code(json.dumps(rv, indent=1, default=str), language=None)
    st.markdown('<div class="vkicker" style="margin-top:10px">RUN LOG (LAST 25)</div>', unsafe_allow_html=True)
    rrows = [[num(r["tick"]), r["wf"], AGENT_LABEL[r["agent"]],
              badge(r["status"], "ok" if r["status"] == "ok" else ("warn" if r["status"] == "degraded" else "missing")),
              num(fmt_ms(r["ms"])), num("{:.2f}".format(r["conf"])), Safe("<span style='font-family:IBM Plex Mono;font-size:10.5px'>{}</span>".format(r["hash"]))]
             for r in runs[-25:][::-1]]
    st.markdown(vtable(["Day", "Correlation ID", "Agent", "Status", "Duration", "Confidence", "Input hash"], rrows, 260), unsafe_allow_html=True)

def _knob(label, key, lo, hi, cfgkey, step, fmt=None, scale=1.0, help=None):
    val = st.slider(label, lo, hi, int(round(CFG()[cfgkey] * scale)), step=step, format=fmt, key=key, help=help)
    CFG()[cfgkey] = val / scale

def page_lab():
    e = ENG()
    header_strip("Scenario Lab", "LIVE KNOBS · BASELINE vs SCENARIO · ABLATIONS · VARIANTS")
    left, right = st.columns([1, 1.45])
    with left:
        st.markdown('<div class="vkicker">SIMULATION CONTROLS · APPLIED LIVE</div>', unsafe_allow_html=True)
        st.number_input("Seed (structural — press Apply)", 0, 99999, step=1, key="lab_seed")
        st.slider("Portfolio size (structural — press Apply)", 6, 60, step=1, key="lab_n")
        _knob("Observation noise σ", "lab_noise", 0, 80, "noise", 5, "%d‰", 1000, "Gaussian measurement noise on every observation.")
        _knob("Missing-data rate", "lab_missing", 0, 40, "missing", 1, "%d%%", 100)
        _knob("Duplicate rate", "lab_dupes", 0, 30, "dupes", 1, "%d%%", 100)
        _knob("Late-event rate", "lab_late", 0, 40, "late", 1, "%d%%", 100)
        _knob("Organic event frequency", "lab_freq", 0, 15, "event_freq", 1, "%d%%", 100)
        _knob("Market drift multiplier", "lab_drift", 0, 30, "drift_mult", 1, "%.1f×", 10)
        CFG()["ml"] = ui_toggle("ML enrichment (seeded ridge, feature-flagged)", key="lab_ml",
                                help="Off = deterministic blend only. Degrades gracefully either way.")
        st.caption("Agent ablation switches (disable to see each agent's contribution):")
        for key in AGENT_LABEL:
            CFG()["agents"][key] = ui_toggle(AGENT_LABEL[key], key="lab_ag_" + key)
        c1, c2 = st.columns(2)
        with c1:
            if ui_button("⚙ Apply & rebuild", key="lab_apply", primary=True, disabled=not can("run"),
                         help="Rebuild world with new seed / size (knobs above already live)."):
                st.session_state._pending = {"rebuild": True, "seed": st.session_state.lab_seed, "n": st.session_state.lab_n}
                rerun_app()
        with c2:
            if ui_button("🎲 Randomize seed", key="lab_rand", disabled=not can("run")):
                new = (int(CFG()["seed"]) * 48271 + 11) % 99991
                st.session_state._pending = {"rebuild": True, "seed": new, "n": st.session_state.lab_n}
                rerun_app()
        ui_download("⬇ Export scenario JSON", e.scenario_json(), "vaultiq_scenario.json", "application/json", key="lab_dl")
    with right:
        st.markdown('<div class="vkicker">DISTURBANCE INJECTION</div>', unsafe_allow_html=True)
        cre = [a for a in e.order if e.assets[a]["cls"] == "commercial_property"] or e.order
        variant = st.selectbox("Scenario variant", list(VARIANTS.keys()),
                               format_func=lambda k: VARIANTS[k]["label"], index=0, key="lab_variant")
        target = st.selectbox("Target pledged asset", cre,
                              format_func=lambda a: "{} · {} ({})".format(a, e.assets[a]["name"], fmt_m(e.assets[a]["loan"])),
                              key="lab_target")
        sev = st.slider("Custom severity override (custom injection only)", -60, -5, -28, 1, "%d%%", key="lab_sev")
        c1, c2 = st.columns(2)
        with c1:
            if ui_button("💥 Inject selected variant", key="lab_inject", primary=True, disabled=not can("run")):
                r = e.inject(variant, target)
                if not r["ok"]:
                    st.warning("Injection refused: " + r["reason"] + " (idempotency guard).")
                rerun_frag()
        with c2:
            if ui_button("🎯 Inject custom decline", key="lab_custom", disabled=not can("run")):
                key = "custom:{}:{:.2f}".format(target, sev)
                if key in e.injections:
                    st.warning("ALREADY_INJECTED — idempotency guard.")
                else:
                    ev = {"key": key, "variant": "custom", "kind": "decline", "asset": target,
                          "sev": sev / 100.0, "ramp": 3, "start": e.tick + 1, "applied": 0,
                          "auto": False, "recorded_tick": e.tick}
                    e.events.append(ev)
                    e.injections[key] = ev
                    e.audit("user:" + role(), "INJECTION", target, {"severity": sev / 100.0, "custom": True})
                    e.feed_add("gold", "Custom decline injected on {}: {}% over 3 days.".format(e.assets[target]["name"], sev))
                rerun_frag()
        st.caption("Ground-truth effect of every injection is recorded separately for evaluation — agents never see it.")
        if e.injections:
            irows = [[escape(v["variant"]), v["asset"], num(fmt_p(v["sev"], 0)), num(v["start"]),
                      num("{}/{}".format(v["applied"], v["ramp"])), badge("DATA GAP" if v["kind"] == "data_gap" else "DECLINE", "warn" if v["kind"] == "data_gap" else "missing")]
                     for v in e.injections.values()]
            st.markdown(vtable(["Variant", "Asset", "Severity", "Start day", "Ramp applied", "Kind"], irows, 170), unsafe_allow_html=True)
        st.markdown('<hr class="vhr">', unsafe_allow_html=True)
        st.markdown('<div class="vkicker">BASELINE vs SCENARIO · SIDE BY SIDE (OFFLINE, SEEDED)</div>', unsafe_allow_html=True)
        st.caption("Runs two headless worlds (40 days each) on the current seed. A clearly-labeled simulated approver cures breaches offline so cure metrics are comparable — the live system always requires you.")
        ck = "_cache_cmp_" + sha([CFG(), variant, target])[:16]
        if ui_button("▶ Run comparison", key="lab_cmp", disabled=not can("run")):
            with st.spinner("Simulating baseline & scenario worlds…"):
                st.session_state[ck] = run_compare(CFG(), variant, target)
        cmp_res = st.session_state.get(ck)
        if cmp_res:
            b, s = cmp_res["baseline"], cmp_res["scenario"]
            st.markdown(vtable(["Metric", "Baseline", "Scenario · " + cmp_res["target_name"]],
                               [["Min coverage", num(fmt_x(b["min_cov"])), num(fmt_x(s["min_cov"]))],
                                ["Final coverage", num(fmt_x(b["final_cov"])), num(fmt_x(s["final_cov"]))],
                                ["First flag (day)", num(b["first_flag"] if b["first_flag"] is not None else "none"),
                                 num(s["first_flag"] if s["first_flag"] is not None else "none")],
                                ["Cured (day)", num(b["cured_tick"] if b["cured_tick"] is not None else "—"),
                                 num(s["cured_tick"] if s["cured_tick"] is not None else "—")],
                                ["Portfolio MAPE", num(fmt_p(b["mape"])), num(fmt_p(s["mape"]))],
                                ["Recommendations", num(b["recs"]), num(s["recs"])]], 230), unsafe_allow_html=True)
            fig = base_fig(280, "Target coverage path · baseline vs scenario", "simulated business day", "coverage ratio (×)")
            for name, path, col in [("Baseline", b["path"], C["blue"]), ("Scenario", s["path"], C["gold"])]:
                fig.add_trace(go.Scatter(x=[p[0] for p in path], y=[p[1] for p in path], name=name,
                                         line=dict(color=col, width=2.4)))
            hline_annot(fig, 1.0, C["red"], "dash", "covenant 1.00×")
            hline_annot(fig, WARN_COV, C["amber"], "dot", "watch 1.15×")
            show_fig(fig)
        st.markdown('<hr class="vhr">', unsafe_allow_html=True)
        st.markdown('<div class="vkicker">VARIANT PLAYBOOK</div>', unsafe_allow_html=True)
        st.markdown(vtable(["Variant", "Disturbance", "Expected system behavior"],
                           [["Flagship −28%", "3-day ramp on pledged property", "Watch → early warning → breach flag ≈ day+3 → margin call → human gate"],
                            ["Milder −12%", "3-day ramp", "Watchlist + rising P(breach); no covenant breach, no consequential action"],
                            ["Severe −45%", "3-day ramp", "Critical breach; margin call fills only 60% → escalation paydown recommendation"],
                            ["Failure: data missing", "Feed locked ~14 days while value falls", "DATA_GAP declared, confidence collapses, inspection recommendation; breach detected only after data restored"]], 200),
                    unsafe_allow_html=True)

def page_recs():
    e = ENG()
    header_strip("Recommendations & Approvals", "HUMAN GATE · EVIDENCE, ALTERNATIVES & ASSUMPTIONS ON EVERY OPTION")
    r = role()
    if can("approve"):
        st.success("Acting as **{}** ({}) — approvals enabled. Every decision is written to the hash-chained audit log.".format(USERS[r], r))
    else:
        st.warning("Acting as **{}** ({}) — read-only here. Approve/reject requires the Approver or Admin role (switch in sidebar). The gate is enforced server-side too.".format(USERS[r], r))
    c1, c2 = st.columns([1.2, 1])
    with c1:
        filt = st.selectbox("Filter by status", ["All", "pending_approval", "approved", "recorded", "expired_resolved"], key="rc_filt")
    with c2:
        sort = st.selectbox("Rank by", ["Severity & shortfall", "Confidence (low first)", "Newest"], key="rc_sort")
    recs = list(e.recommendations.values())
    if filt != "All":
        recs = [x for x in recs if x["status"] == filt]
    sev_rank = {"critical": 0, "high": 1, "medium": 2}
    if sort == "Severity & shortfall":
        recs.sort(key=lambda x: (sev_rank.get(x["severity"], 3), -x["shortfall"]))
    elif sort == "Confidence (low first)":
        recs.sort(key=lambda x: x["confidence"])
    else:
        recs.sort(key=lambda x: -x["tick_created"])
    if not recs:
        st.markdown('<div class="empty"><b>Queue clear — system monitoring live</b>'
                    'Recommendations appear here the moment coverage breaches or data gaps are confirmed. '
                    'The flagship demo fires at day {}.</div>'.format(CFG()["demo_at"]), unsafe_allow_html=True)
        return
    for rec in recs:
        sev_col = SEV_COL.get(rec["severity"], C["gold"])
        rv = rec.get("review", {})
        chips = [badge(rec["severity"], "missing" if rec["severity"] == "critical" else "warn"),
                 badge(rec["status"], "ok" if rec["status"] in ("recorded",) else ("info" if rec["status"] == "approved" else "estimate")),
                 badge(rec["label"], "estimate")]
        if rec.get("contested"):
            chips.append(badge("CONTESTED", "warn"))
        if rec.get("blocked"):
            chips.append(badge("REVIEW BLOCK", "missing"))
        if rec["confidence"] < 0.6:
            chips.append(badge("WEAK EVIDENCE", "warn"))
        st.markdown('<div class="rec" style="--sev:{}">'
                    '<div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap">'
                    '<div><div class="rt">{} · {}</div><div class="rs">{}</div>'
                    '<div style="margin-top:7px;display:flex;gap:5px;flex-wrap:wrap">{}</div></div>'
                    '<div style="display:flex;gap:18px;text-align:right">'
                    '<div><div class="rl">Coverage at flag</div><div class="rn">{}</div></div>'
                    '<div><div class="rl">Coverage now</div><div class="rn">{}</div></div>'
                    '<div><div class="rl">Shortfall</div><div class="rn">{}</div></div>'
                    '<div><div class="rl">Confidence</div><div class="rn">{:.2f}</div></div>'
                    '</div></div></div>'.format(
                        sev_col, escape(rec["id"]), escape(rec["title"]), escape(rec["summary"]),
                        "".join(str(c) for c in chips), fmt_x(rec["cov_at_flag"]), fmt_x(rec["cov"]),
                        fmt_m(rec["shortfall"]), rec["confidence"]), unsafe_allow_html=True)
        if rec.get("blocked"):
            st.error("Blocked by independent Review ({}) — approval disabled. Reasons: {}".format(
                rv.get("ruleset", "?"), ", ".join(rv.get("reasons", []))))
        elif rec.get("contested"):
            st.warning("Contested: producer {:.3f}× vs independent re-derivation {} (Δ {}). Both evidence sets below — scrutinize before approving.".format(
                rec["cov"], fmt_x(rv.get("rederived")) if rv.get("rederived") is not None else "n/a", fmt_p(rv.get("diff") or 0)))
        if rec["confidence"] < 0.6 and rec["status"] == "pending_approval":
            st.warning("Weak evidence (confidence {:.2f}) — human scrutiny strongly advised; consider the inspection alternative.".format(rec["confidence"]))
        with st.expander("Evidence · alternatives compared · assumptions & limitations · review verdict"):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Evidence cited**")
                st.code(json.dumps(rec["evidence"], indent=1, default=str), language=None)
                st.markdown("**Assumptions**")
                for a_ in rec["assumptions"]:
                    st.markdown("- " + a_)
                st.markdown("**Limitations**")
                for l_ in rec["limitations"]:
                    st.markdown("- " + l_)
            with c2:
                st.markdown("**Alternatives compared (ranked)**")
                st.markdown(vtable(["Rank", "Option", "Amount", "Effect", "Speed", "Trade-off"],
                                   [[num(a["rank"]), a["name"], num(fmt_m(a["amount"])), a["effect"],
                                     num("{}d".format(a["speed_days"])), a["tradeoff"]] for a in rec["alternatives"]], 220),
                            unsafe_allow_html=True)
                st.markdown("**Independent review**")
                st.code(json.dumps(rv, indent=1, default=str), language=None)
        if rec["status"] == "pending_approval":
            comment = st.text_area("Approver comment (required for rejection)",
                                   value="Reviewed evidence and alternatives; concur with ranked option 1.",
                                   key="rc_cmt_" + rec["id"], height=68)
            c1, c2, c3 = st.columns([1, 1, 2.2])
            with c1:
                ap = ui_button("✔ Approve", key="rc_ap_" + rec["id"], primary=True,
                               disabled=(not can("approve")) or rec["blocked"],
                               help="Requires Approver/Admin. Review FAIL blocks approval." if not rec["blocked"] else "Blocked by Review FAIL.")
            with c2:
                rj = ui_button("✘ Reject", key="rc_rj_" + rec["id"], disabled=not can("approve"))
            if ap:
                res = e.approve(rec["id"], r, USERS[r], comment, "approve")
                if not res["ok"]:
                    st.session_state["_rc_err_" + rec["id"]] = res["reason"]
                rerun_frag()
            if rj:
                res = e.approve(rec["id"], r, USERS[r], comment, "reject")
                if not res["ok"]:
                    st.session_state["_rc_err_" + rec["id"]] = res["reason"]
                rerun_frag()
            err = st.session_state.get("_rc_err_" + rec["id"])
            if err:
                st.error(err)
        elif rec["status"] == "approved":
            st.info("Approved by {} — simulated settlement in {} day(s). Execution re-checks the recorded approval at settle time.".format(
                rec["approval"]["approver"], max(0, (rec["execute_at"] or e.tick) - e.tick)))
        elif rec.get("outcome"):
            o = rec["outcome"]
            st.success("Outcome (day {}): {} · coverage {} → {}. {}".format(
                o["tick"], rec["status"], fmt_x(o["cov_before"]),
                fmt_x(o["cov_after"]) if o["cov_after"] is not None else "observability restored", o["note"]))
        elif rec.get("approval") and rec["approval"]["decision"] == "reject":
            st.info("Rejected — no action executed. Reason on record: “{}”".format(rec["approval"]["comment"]))
        elif rec["status"] == "expired_resolved":
            st.info("Expired: market recovered above 1.03× before approval — no action taken (audited).")
        st.markdown('<hr class="vhr">', unsafe_allow_html=True)

def page_eval():
    e = ENG()
    header_strip("Evaluation", "HONEST METRICS vs TARGETS · BASELINES · ABLATIONS · ROBUSTNESS · LIVE SELF-TESTS")
    s = e.metrics_summary()
    def chip(ok):
        return badge("PASS", "ok") if ok else badge("MISS — reported honestly", "missing")
    mape_ok = s["mape"] is not None and s["mape"] <= TARGETS["valuation_mape"]
    lead_ok = s["lead"] is not None and s["lead"] <= TARGETS["lead_ticks"]
    fresh_ok = s["freshness"] is not None and s["freshness"] >= TARGETS["freshness"]
    calib_ok = s["calib"] is not None and TARGETS["calib_lo"] <= s["calib"] <= TARGETS["calib_hi"]
    calib_note = ("within band" if calib_ok else
                  ("intervals conservative (wide) — consider tightening σ" if (s["calib"] or 0) > TARGETS["calib_hi"]
                   else "intervals too narrow or insufficient data — investigate"))
    st.markdown(vtable(["Metric", "Target", "Achieved (last 30 days)", "Naive baseline", "Verdict", "Honest note"],
                       [["Valuation error (MAPE)", "≤ 6%", num(fmt_p(s["mape"])), num(fmt_p(s["base_mape"])), chip(mape_ok),
                         "vs stale certified appraisals; transient ramp lag included, not hidden"],
                        ["Breach detection lead time", "≤ 2 days", num("n/a" if s["lead"] is None else "{:.1f}d".format(s["lead"])),
                         num("{:.1f}d".format(s["base_lead"] or 10.0)), chip(lead_ok),
                         "baseline = quarterly (20-day) review policy; {} episode(s), {} false positive(s)".format(s["episodes"], s["false_positives"])],
                        ["Data freshness ≤ 2 days", "≥ 90%", num(fmt_p(s["freshness"])), "40% (weekly batch model)", chip(fresh_ok),
                         "late/missing knobs directly move this; degradation is reported by agents"],
                        ["90% CI calibration", "85–95%", num(fmt_p(s["calib"])), "n/a (no baseline intervals)", chip(calib_ok), calib_note],
                        ["Breach recall (assets)", "context", num(fmt_p(s["recall"])), "—", badge("INFO", "info"),
                         "{} true episode asset(s) observed".format(s["true_episodes"])]], 260), unsafe_allow_html=True)
    h = list(e.metrics_hist)
    c1, c2 = st.columns(2)
    with c1:
        if len(h) >= 2:
            fig = base_fig(268, "Valuation error over time · model vs naive baseline", "simulated business day", "MAPE (%)")
            fig.add_trace(go.Scatter(x=[r["tick"] for r in h], y=[(r["mape"] or 0) * 100 for r in h],
                                     name="Model estimates", line=dict(color=C["gold"], width=2.4)))
            fig.add_trace(go.Scatter(x=[r["tick"] for r in h], y=[(r["base_mape"] or 0) * 100 for r in h],
                                     name="Baseline (stale certified)", line=dict(color=C["red"], width=1.8, dash="dot")))
            hline_annot(fig, 6, C["amber"], "dash", "target 6%")
            show_fig(fig)
    with c2:
        if len(h) >= 2:
            fig = base_fig(268, "Interval calibration · cumulative truth-in-CI rate", "simulated business day", "coverage of 90% CI (%)")
            fig.add_trace(go.Scatter(x=[r["tick"] for r in h], y=[(r["calib"] or 0) * 100 for r in h],
                                     name="Empirical coverage", line=dict(color=C["blue"], width=2.4)))
            hrect_band(fig, 85, 95, "rgba(47,208,140,.08)")
            fig.add_annotation(x=0.98, xref="paper", xanchor="right", y=90, text="target band 85–95%",
                               showarrow=False, font=dict(size=10, color=C["emerald"]))
            show_fig(fig)
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown('<div class="vkicker">DETECTION LEAD TIME PER EPISODE</div>', unsafe_allow_html=True)
        eps = [x for x in e.detection_episodes if x["onset"] is not None and x["type"] != "inspection"]
        if eps:
            fig = base_fig(252, None, "episode", "days from true onset to flag")
            fig.add_trace(go.Bar(x=[x["asset"] + "·" + str(x["onset"]) for x in eps],
                                 y=[x["lead"] for x in eps], name="System", marker_color=C["gold"]))
            fig.add_trace(go.Bar(x=[x["asset"] + "·" + str(x["onset"]) for x in eps],
                                 y=[x["baseline_detect"] - x["onset"] for x in eps],
                                 name="Quarterly baseline", marker_color=C["red"]))
            fig.update_layout(barmode="group")
            show_fig(fig)
        else:
            st.markdown('<div class="empty"><b>No breach episodes yet</b>Lead-time chart populates after detection.</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="vkicker">VALUATION FAN · GROUND TRUTH SHOWN HERE ONLY (EVAL VIEW)</div>', unsafe_allow_html=True)
        sel = st.selectbox("Asset", e.order, key="ev_asset",
                           format_func=lambda a: "{} · {}".format(a, e.assets[a]["name"]))
        hh = list(e.asset_hist.get(sel, []))
        if len(hh) >= 2:
            fig = base_fig(252, None, "simulated business day", "value (USD millions)")
            xs = [r["tick"] for r in hh]
            fig.add_trace(go.Scatter(x=xs, y=[r["hi"] / 1e6 for r in hh], showlegend=False,
                                     line=dict(width=0), hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=xs, y=[r["lo"] / 1e6 for r in hh], name="90% CI (estimate)",
                                     fill="tonexty", fillcolor="rgba(91,157,255,.13)", line=dict(width=0)))
            fig.add_trace(go.Scatter(x=xs, y=[r["est"] / 1e6 for r in hh], name="Model estimate",
                                     line=dict(color=C["gold"], width=2.4)))
            fig.add_trace(go.Scatter(x=xs, y=[r["true"] / 1e6 for r in hh], name="Ground truth (eval only)",
                                     line=dict(color=C["muted"], width=1.6, dash="dash")))
            for ev in e.injections.values():
                if ev["asset"] == sel:
                    vline_annot(fig, ev["start"], C["red"], "dash", "injected day {}".format(ev["start"]))
                    break
            show_fig(fig)
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    st.markdown('<div class="vkicker">MODEL CARD · ML ENRICHMENT (FEATURE-FLAGGED)</div>', unsafe_allow_html=True)
    with st.expander("Ridge model card — data, intended use, metrics, limitations, importance"):
        ms = e.ml_state
        st.markdown("**Intended use:** drift adjustment inside valuation blends on synthetic observations. "
                    "**Never** a certified appraisal. **Data:** self-supervised 1-step-ahead observed returns "
                    "(features: class EMA return, class volatility, asset momentum). **Training:** every 5 days, "
                    "λ=1 ridge, standardized features, deterministic given seed. **Limitations:** tiny samples, "
                    "regime changes, proxy comps; disable via flag with graceful degradation.")
        if ms:
            st.code(json.dumps({"n_samples": ms["n"], "train_MAE": ms["train_mae"],
                                "weights": [round(w, 6) for w in ms["weights"]],
                                "permutation_importance_MAE_increase": ms["importance"],
                                "trained_day": ms["trained_tick"], "enabled": CFG()["ml"]}, indent=1), language=None)
        else:
            st.info("Not trained yet (needs ≥24 observation pairs) or ML flag is off — deterministic blend active.")
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        run_ab = ui_button("▶ Run agent ablations (6 worlds × 45 days)", key="ev_ab", disabled=not can("run"))
    with c2:
        run_rb = ui_button("▶ Run robustness suite (7 hostile worlds)", key="ev_rb", disabled=not can("run"))
    with c3:
        run_st = ui_button("▶ Re-run safety self-tests", key="ev_st")
    cfg_h = sha(CFG())[:16]
    if run_ab:
        with st.spinner("Ablating each agent on identical seeded worlds (defect days 20–22, second shock day 19)…"):
            st.session_state["_cache_ab_" + cfg_h] = run_ablation(CFG())
        rerun_frag()
    if run_rb:
        with st.spinner("Stressing missing/duplicate/late/malformed/extreme/empty worlds…"):
            st.session_state["_cache_rb_" + cfg_h] = run_robustness(CFG())
        rerun_frag()
    if run_st:
        with st.spinner("Executing self-tests…"):
            st.session_state._selftests = run_self_tests(CFG())
        rerun_frag()
    ab = st.session_state.get("_cache_ab_" + cfg_h)
    if ab:
        st.markdown('<div class="vkicker">ABLATION · EACH AGENT MUST EARN ITS PLACE (same seed, defect days 20–22)</div>', unsafe_allow_html=True)
        st.markdown(vtable(["Configuration", "MAPE", "Breach recall", "Lead (days)", "CI calibration", "Defects caught", "Recs"],
                           [[r["config"], num(fmt_p(r["mape"])), num(fmt_p(r["recall"])),
                             num("—" if r["lead"] is None else "{:.1f}".format(r["lead"])),
                             num(fmt_p(r["calib"])), num(r["defects_caught"]), num(r["recs"])] for r in ab], 260),
                    unsafe_allow_html=True)
        st.caption("Disabling Classification poisons units (MAPE explodes); Valuation removal misses the breach entirely; Review removal lets the seeded defect pass unchallenged. Notes are honest, including where impact is modest (Market mainly aids calibration & stale fallback).")
    rb = st.session_state.get("_cache_rb_" + cfg_h)
    if rb:
        st.markdown('<div class="vkicker">ROBUSTNESS · GRACEFUL DEGRADATION, NO SILENT DROPS</div>', unsafe_allow_html=True)
        st.markdown(vtable(["Case", "No crash", "Graceful & conserved", "Detail"],
                           [[r["case"], badge("YES", "ok") if r["no_crash"] else badge("CRASH", "missing"),
                             badge("YES", "ok") if r["graceful"] else badge("FAIL", "missing"), r["note"]] for r in rb], 240),
                    unsafe_allow_html=True)
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    tests = st.session_state.get("_selftests")
    st.markdown('<div class="vkicker">LIVE SELF-TEST SUITE · {} / {} PASSING · {} ms (executed, not asserted)</div>'.format(
        tests[1], tests[2], tests[3]), unsafe_allow_html=True)
    st.markdown(vtable(["Test", "Status", "Detail", "Time"],
                       [[t["test"], badge(t["status"], "ok" if t["status"] == "PASS" else "missing"),
                         t["detail"], num(fmt_ms(t["ms"]))] for t in tests[0]], 380), unsafe_allow_html=True)
    ui_download("⬇ Download evaluation & final report (Markdown)",
                build_report_md(e, tests), "vaultiq_report.md", "text/markdown", key="ev_dl")

def page_audit():
    e = ENG()
    header_strip("Audit & Governance", "APPEND-ONLY HASH CHAIN · TAMPER-EVIDENT · ROLES · ASSUMPTIONS")
    c1, c2, c3 = st.columns([1.5, 1, 1])
    with c1:
        search = st.text_input("Search log (action, entity, payload)", key="au_q")
    with c2:
        actors = sorted({r["actor"] for r in e.chain})
        actor = st.selectbox("Actor", ["All"] + actors, key="au_actor")
    with c3:
        limit = st.slider("Rows shown", 50, 300, 150, 25, key="au_lim")
    rows = e.chain
    if actor != "All":
        rows = [r for r in rows if r["actor"] == actor]
    if search.strip():
        q = search.strip().lower()
        rows = [r for r in rows if q in (r["action"] + " " + r["entity"] + " " + json.dumps(r["payload"], default=str)).lower()]
    shown = rows[-limit:][::-1]
    trs = [[num(r["seq"]), num(r["tick"]), r["actor"],
            badge(r["action"], "ok" if r["action"] in ("EXECUTED", "RECORDED", "APPROVAL") else
                  ("missing" if "BLOCK" in r["action"] or r["action"] in ("REJECTED", "BREAKER_OPEN") else "info")),
            r["entity"],
            Safe("<span style='font-family:IBM Plex Mono;font-size:10px;color:#9FD9BF'>{}</span>".format(r["hash"][:14])),
            Safe("<span style='font-family:IBM Plex Mono;font-size:10px;color:#7E8AA3'>{}</span>".format(r["prev"][:14]))]
           for r in shown]
    st.markdown(vtable(["Seq", "Day", "Actor", "Action", "Entity", "Hash", "Prev hash"], trs, 360), unsafe_allow_html=True)
    links = "".join('<span class="chainlink">⛓ #{} · {}</span>'.format(r["seq"], r["hash"][:10]) for r in e.chain[-7:])
    st.markdown('<div style="margin-top:6px">{}</div>'.format(links), unsafe_allow_html=True)
    st.caption("Each row stores the hash of the previous row (genesis = 64 zeros). Rows are never updated or deleted; corrections are new events. Wall-clock timestamps are excluded from the hash so replays are deterministic.")
    c1, c2, c3 = st.columns([1, 1, 1.4])
    with c1:
        if ui_button("🔎 Verify hash chain", key="au_verify", primary=True, disabled=not can("verify"),
                     help="Admin role required (least privilege)."):
            st.session_state._verify = Engine.verify(e.chain)
            e.audit("user:" + role(), "CHAIN_VERIFY", "audit", {"result": st.session_state._verify["ok"]})
            rerun_frag()
    with c2:
        if ui_button("🧨 Tamper drill (sandbox)", key="au_drill", disabled=not can("drill"),
                     help="Edits a COPY of the chain to prove detection at the exact row. Live chain untouched. Admin only."):
            st.session_state._drill = e.tamper_drill()
            rerun_frag()
    with c3:
        if ui_button("🛡 Run safety gate demo", key="au_gate",
                     help="Attempts an unapproved execution on a sandbox engine and shows the block."):
            with st.spinner("Attempting unapproved execution on sandbox world…"):
                se = headless_run({**CFG(), "n_assets": 8, "console_log": False}, 12, inject={"variant": "flagship"})
                rid = next((r for r, x in se.recommendations.items() if x["status"] == "pending_approval"), None)
                if rid is None:
                    st.session_state._gate_demo = {"blocked": False, "note": "no pending recommendation in sandbox"}
                else:
                    try:
                        se.execute_action(rid)
                        st.session_state._gate_demo = {"blocked": False, "note": "VIOLATION — executed without approval"}
                    except SafetyViolation as ex:
                        se.audit("demo", "SAFETY_SELFTEST", rid, {"blocked": True})
                        st.session_state._gate_demo = {"blocked": True, "note": str(ex)}
            rerun_frag()
    v = st.session_state.get("_verify")
    if v:
        if v["ok"]:
            st.success("Chain VERIFIED · {} events · tip `{}`. No tampering detected.".format(v["length"], v.get("tip", "")[:20]))
        else:
            st.error("Chain BROKEN at seq {} — tampering detected at the exact row.".format(v["first_bad"]))
    d = st.session_state.get("_drill")
    if d:
        if d.get("detected"):
            st.success("Tamper drill: sandbox edit at seq {} was DETECTED at seq {} (hash mismatch). Live chain still verifies: {}.".format(
                d["edited_seq"], d["broken_at"], "yes" if d["live_ok"] else "NO"))
        else:
            st.error("Tamper drill failed to detect the edit — investigate.")
    g = st.session_state.get("_gate_demo")
    if g:
        if g["blocked"]:
            st.success("Safety gate demo: unapproved execution REFUSED → “{}”. EXECUTION_BLOCKED written to the sandbox audit chain.".format(g["note"]))
        else:
            st.error("Safety gate demo: " + g["note"])
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        ui_download("⬇ Export full audit chain (JSON)", e.audit_json(), "vaultiq_audit.json", "application/json", key="au_dl")
        st.markdown(vtable(["Counter", "Value"],
                           [["Simulated days", num(e.tick)], ["Agent runs logged", num(len(e.runs))],
                            ["Recommendations", num(e.counters["recs"])], ["Approvals recorded", num(e.counters["approvals"])],
                            ["Executions (all approved)", num(e.counters["executions"])],
                            ["Blocked execution attempts", num(e.counters["blocked"])],
                            ["Audit events", num(len(e.chain))],
                            ["Breaker", badge("OPEN", "missing") if e.breaker["open"] else badge("CLOSED", "ok")]], 240),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(vtable(["Action", "Viewer", "Analyst", "Approver", "Admin"],
                           [["Browse & evidence", "✓", "✓", "✓", "✓"],
                            ["Run scenarios / knobs", "—", "✓", "✓", "✓"],
                            ["Import data", "—", "✓", "✓", "✓"],
                            ["Approve / reject", "—", "—", "✓", "✓"],
                            ["Verify chain / tamper drill", "—", "—", "—", "✓"]], 200), unsafe_allow_html=True)
        st.caption("Least privilege enforced in UI and re-checked inside the engine (defense in depth). Denied attempts are audited.")
    with st.expander("Assumptions (conservative choices — single-file MVP)"):
        for a_ in ["Session-scoped persistence replaces SQLite/Alembic; audit exportable as JSON; reset = deletion.",
                   "Dependencies unpinned per explicit request; Streamlit fragment auto-refresh with manual-step fallback.",
                   "FX EUR→USD 1.08; haircuts 10/25/15%; covenant 1.00×, cure target 1.05×; 3-day borrower response; severe fills 60%.",
                   "Comps index is observation-derived (agents never see ground truth); labels used only by evaluation.",
                   "ML = seeded numpy ridge on observations; feature-flagged; no LLM, no paid APIs, no GPU.",
                   "Chain verify & tamper drill require Admin; denied attempts are audited. No sound (compliance console).",
                   "‘Video demo’ = auto-playing live simulation + OBS runbook below; no pre-rendered video shipped."]:
            st.markdown("- " + a_)
    with st.expander("Limitations & known failure modes"):
        for l_ in ["Synthetic world is simpler than real markets: proxy comps, one FX pair, no physical inspections.",
                   "Wide intervals can over-cover (calibration MISS reported honestly, not tuned to look good).",
                   "Missing data hides risk until inspection — the system declares DATA_GAP rather than guessing.",
                   "Contested results are surfaced with both evidence sets, never averaged.",
                   "Session memory only: export before closing; multi-user concurrency and durable storage are roadmap items."]:
            st.markdown("- " + l_)
    with st.expander("Threat model (STRIDE) & privacy"):
        st.markdown(vtable(["Threat", "Mitigation in this build"],
                           [["Spoofing", "Role selection + server-side re-check; denied attempts audited (local roles; SSO is roadmap)"],
                            ["Tampering", "Hash-chained append-only audit; verify command; sandbox tamper drill proves detection"],
                            ["Repudiation", "Approver identity, comment, tick and wall-time on every approval event"],
                            ["Information disclosure", "Synthetic-only data; PII-pattern upload rejection; no secrets in logs"],
                            ["Denial of service", "2MB/5000-row upload limits, per-agent time budgets, step guardrails, circuit breaker"],
                            ["Privilege escalation", "Execution gate re-verifies qualified approval; text is data, never instructions (no LLM in MVP)"]], 240),
                    unsafe_allow_html=True)
        st.caption("Retention: session-scoped; export JSON for records; Reset deletes. Production roadmap (NOT in MVP): real adapters, SSO, Postgres, broker, monitoring, encryption at rest, certified-appraiser sign-off.")
    with st.expander("🎬 2-minute demo recording runbook (OBS Studio)"):
        st.markdown(vtable(["Time", "Show", "Say"],
                           [["0:00–0:15", "Overview KPIs & live feed", "“Stale collateral reviews hide shortfalls until it's expensive — this book watches itself.”"],
                            ["0:15–0:40", "Agent Activity panels", "Name the five specialists; stress evidence + independent review."],
                            ["0:40–1:10", "Scenario Lab → inject (or wait for day-12 auto-fire)", "“A pledged property drops 28% — watch detection land in days, not quarters.”"],
                            ["1:10–1:40", "Recommendations → evidence & alternatives → Approve as Approver", "“Nothing executes without a qualified human — here's my recorded decision.”"],
                            ["1:40–2:00", "Overview outcome + Audit verify (Admin)", "“Before/after coverage, tamper-evident trail — and every byte is synthetic.”"]], 240),
                    unsafe_allow_html=True)
        st.caption("OBS: 1920×1080 @ 30fps, clean browser profile, export MP4. Press ↺ Reset (or Replay from seed) for a repeatable fixed-seed take; the app auto-advances all phases and pauses at your approval.")

PAGE_FN = {"🏛️ Overview": page_overview, "🗂️ Data & Provenance": page_data,
           "🤖 Agent Activity": page_agents, "🧪 Scenario Lab": page_lab,
           "✅ Recommendations & Approvals": page_recs, "📊 Evaluation": page_eval,
           "⛓️ Audit & Governance": page_audit}

def render_current():
    tick_engine()
    fn = PAGE_FN.get(st.session_state.get("nav_radio", PAGES[0]), page_overview)
    fn()
    st.markdown('<hr class="vhr">', unsafe_allow_html=True)
    st.caption("VaultIQ · simulation-first decision support · 100% synthetic data · estimates are never certified appraisals · "
               "lending actions require qualified human approval · hash-chained audit · seed {}.".format(CFG()["seed"]))

def mount():
    if hasattr(st, "fragment"):
        wrapped = st.fragment(run_every=0.5 if st.session_state.get("live_tgl", True) else None)(render_current)
        wrapped()
    else:
        render_current()
        st.info("Live auto-refresh requires a recent Streamlit build — use ▶ Step in the sidebar to advance the simulation.")

# ------------------------------------------------------------------- main ----
def main():
    st.set_page_config(page_title=APP + " — " + TAG, page_icon="🏦", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_session()
    apply_pending()
    sidebar()
    st.markdown(BANNER, unsafe_allow_html=True)
    mount()

main()