"""LangGraph agent that writes incident reports and checks its own facts.

triage -> draft -> verify -> (retry draft | fall back to template) -> done

The model is any OpenAI-compatible endpoint, for example an open-weight model
served by Ollama or vLLM on your own machine, so footage and incident data stay
on site. With no endpoint set, reports come from the template.
"""
import json
import os
import re
import urllib.request
from typing import TypedDict

from langgraph.graph import END, StateGraph

SEVERITY = {"wrong_way": "critical", "stopped_vehicle": "high", "sudden_lane_change": "medium"}


class State(TypedDict, total=False):
    incident: dict
    severity: str
    draft: str
    attempts: int
    ok: bool
    source: str


def triage(s):
    i = s["incident"]
    sev = SEVERITY.get(i["kind"])
    if sev is None:  # speeding: scale by how far over the limit
        sev = "high" if i["speed_kmh"] > 1.3 * i["detail"]["limit_kmh"] else "medium"
    return {"severity": sev, "attempts": 0}


def template(s):
    i = s["incident"]
    facts = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in i["detail"].items())
    text = (f"[{s['severity'].upper()}] {i['kind'].replace('_', ' ').capitalize()} by vehicle "
            f"#{i['track_id']} at {i['time_s']} s in {i['lane']}, {i['speed_kmh']} km/h ({facts}).")
    return {"draft": text, "source": "template", "ok": True}


def call_llm(prompt):
    body = {"model": os.environ.get("ROADWATCH_MODEL", "qwen2.5:3b"), "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(os.environ["ROADWATCH_LLM_URL"].rstrip("/") + "/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


def numbers(text):
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}


def grounded(text, incident):
    """True if the text names the vehicle and invents no numbers."""
    return numbers(text) <= numbers(json.dumps(incident)) and str(incident["track_id"]) in text


def build_agent(llm=None):
    llm = llm or (call_llm if os.environ.get("ROADWATCH_LLM_URL") else None)

    def draft(s):
        prompt = ("Write a two-sentence incident report for a traffic control room. Use only these "
                  f"facts and copy numbers exactly. Severity: {s['severity']}. Facts: {json.dumps(s['incident'])}")
        try:
            return {"draft": llm(prompt), "attempts": s["attempts"] + 1, "source": "llm"}
        except Exception:
            return {"draft": "", "attempts": 2}

    def verify(s):
        return {"ok": grounded(s["draft"], s["incident"])}

    g = StateGraph(State)
    for name, fn in (("triage", triage), ("write", draft), ("verify", verify), ("template", template)):
        g.add_node(name, fn)
    g.set_entry_point("triage")
    g.add_conditional_edges("triage", lambda s: "write" if llm else "template")
    g.add_edge("write", "verify")
    g.add_conditional_edges("verify", lambda s: END if s["ok"] else ("write" if s["attempts"] < 2 else "template"))
    g.add_edge("template", END)
    return g.compile()
