"""The recipe for skill, an agent with tools.   python recipes4.py skill"""

from recipes3 import *

SK = ["sys", "frame", "q", "tool", "et", "es", "lt", "la"]


def skill_text(r, g):
    """a run in the Qwen3.5 chat template, thinking of all turns kept; None for runs with a user turn in the middle or without thinking"""
    m = []
    tools = None
    users = 0
    think = False
    for x in r["conversation"]:
        a = x["role"]
        if a == "system":
            m.append(dict(role="system", content=x["content"]))
            tools = x.get("tools")
        elif a == "user":
            users += 1
            m.append(dict(role="user", content=x["content"]))
        elif a == "tool":
            m.append(dict(role="tool", content=x["content"]))
        else:
            th = x.get("think") or ""
            think |= bool(th.strip())
            y = dict(role="assistant", content=x.get("content") or "", reasoning_content=th)
            if x.get("tool_calls"):
                y["tool_calls"] = [dict(type="function", function=dict(name=c["name"], arguments=c["arguments"])) for c in x["tool_calls"]]
            m.append(y)
    if users != 1 or not think:
        return None
    return g.render(
        messages=m,
        tools=[dict(type="function", function=t) if "function" not in t else t for t in tools] if tools else None,
        add_generation_prompt=False,
    )


@recipe("qwen35", "skill", "BF16", "qwen35")
def skill(t):
    P = P_(SK)
    w = Parts(t, names(SK), 248320, None, None, batch=8)
    g = tp_of("Qwen/Qwen3.5-27B")
    out = 0
    for r in lines("datasets/reasonwang/skillgym-sft", "miniswe.jsonl"):
        x = skill_text(r, g)
        if x is None:
            out += 1
            continue
        w.add(parse_chatml(x, P))
    print("   left out", out)
    return w


if __name__ == "__main__":
    for k in sys.argv[1:]:
        print("##", k, flush=True)
        run(k)
