#!/usr/bin/env python3
"""delegate.py — Claude(대장)가 GPT / Gemini에게 일을 나눠주는 CLI. 표준 라이브러리만 사용.

  python3 delegate.py gpt    "프롬프트"            # GPT에 작업
  python3 delegate.py gemini "프롬프트" -f a.py    # 파일을 컨텍스트로 첨부
  python3 delegate.py both   "프롬프트"            # 둘에 병렬로 같은 작업 (비교/교차검증)
  echo "긴 프롬프트" | python3 delegate.py gpt -   # stdin
  python3 delegate.py usage                        # 누적 토큰 사용량
  python3 delegate.py models gpt|gemini            # 사용 가능한 모델 목록

토큰 절약 장치: 저가 모델 기본값, 출력 토큰 상한(--max), 추론 노력 낮음,
동일 요청 캐시(.delegate/cache), 첨부 파일 크기 상한, 사용량 로그(.delegate/usage.jsonl).
"""
import argparse, concurrent.futures as cf, hashlib, json, os, sys, time, urllib.request, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent / ".delegate"
CACHE, LOG = ROOT / "cache", ROOT / "usage.jsonl"
MODELS = {"gpt": os.environ.get("DELEGATE_GPT_MODEL", "gpt-5-mini"),
          "gemini": os.environ.get("DELEGATE_GEMINI_MODEL", "gemini-2.5-flash")}
SYSTEM = "You are a worker agent for a lead engineer. Be concise and precise. Output only what is asked; no preamble."
MAX_FILE_CHARS = 40_000

def http(url, body=None, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 2:
                time.sleep(2 ** (attempt + 1)); continue
            sys.exit(f"[{url.split('/')[2]}] HTTP {e.code}: {e.read().decode()[:500]}")

# 키는 클라우드 환경의 네트워크 시크릿으로 프록시가 주입한다. 로컬 실행 시엔 환경변수 사용.
def gpt(prompt, system, model, max_tokens, effort):
    body = {"model": model, "max_completion_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    if effort: body["reasoning_effort"] = effort
    r = http("https://api.openai.com/v1/chat/completions", body,
             {"Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "sk-proxy-injected")})
    u = r.get("usage", {})
    return r["choices"][0]["message"].get("content") or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0)

def gemini(prompt, system, model, max_tokens, effort):
    cfg = {"maxOutputTokens": max_tokens}
    if effort: cfg["thinkingConfig"] = {"thinkingBudget": {"minimal": 0, "low": 512, "medium": 2048, "high": 8192}[effort]}
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": cfg}
    r = http(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", body,
             {"x-goog-api-key": os.environ.get("GEMINI_API_KEY", "proxy-injected")})
    u = r.get("usageMetadata", {})
    parts = (r.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return text, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)

PROVIDERS = {"gpt": gpt, "gemini": gemini}

def run(name, prompt, a):
    model = a.model or MODELS[name]
    key = hashlib.sha256(json.dumps([name, model, a.system, prompt, a.max, a.effort]).encode()).hexdigest()[:24]
    cached = CACHE / f"{key}.json"
    if not a.no_cache and cached.exists():
        return json.loads(cached.read_text())["text"], 0, 0, True
    text, tin, tout = PROVIDERS[name](prompt, a.system, model, a.max, a.effort)
    ROOT.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
    cached.write_text(json.dumps({"text": text}, ensure_ascii=False))
    with LOG.open("a") as f:
        f.write(json.dumps({"t": int(time.time()), "p": name, "model": model, "in": tin, "out": tout,
                            "tag": a.tag}) + "\n")
    return text, tin, tout, False

def build_prompt(a):
    p = sys.stdin.read() if a.prompt == "-" else a.prompt
    for fp in a.file or []:
        s = Path(fp).read_text(errors="replace")
        if len(s) > MAX_FILE_CHARS:
            s = s[:MAX_FILE_CHARS] + f"\n...[truncated {len(s) - MAX_FILE_CHARS} chars]"
        p += f"\n\n--- {fp} ---\n{s}"
    return p

def usage():
    if not LOG.exists(): return print("사용 기록 없음")
    tot = {}
    for line in LOG.read_text().splitlines():
        r = json.loads(line); k = (r["p"], r["model"])
        c = tot.setdefault(k, [0, 0, 0]); c[0] += 1; c[1] += r["in"]; c[2] += r["out"]
    for (p, m), (n, i, o) in sorted(tot.items()):
        print(f"{p:7} {m:28} calls={n:<5} in={i:<9} out={o}")

def models(name):
    if name == "gpt":
        r = http("https://api.openai.com/v1/models", None,
                 {"Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "sk-proxy-injected")})
        print("\n".join(sorted(m["id"] for m in r["data"])))
    else:
        r = http("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200", None,
                 {"x-goog-api-key": os.environ.get("GEMINI_API_KEY", "proxy-injected")})
        print("\n".join(m["name"].split("/")[-1] for m in r["models"]
                        if "generateContent" in m.get("supportedGenerationMethods", [])))

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "usage": return usage()
    if len(sys.argv) > 2 and sys.argv[1] == "models": return models(sys.argv[2])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("provider", choices=["gpt", "gemini", "both"])
    ap.add_argument("prompt", help="프롬프트, 또는 - 이면 stdin")
    ap.add_argument("-f", "--file", action="append", help="컨텍스트로 붙일 파일 (여러 번 가능)")
    ap.add_argument("-m", "--model", help="모델 지정 (기본: 저가 모델)")
    ap.add_argument("--max", type=int, default=2000, help="출력 토큰 상한 (기본 2000)")
    ap.add_argument("--effort", choices=["minimal", "low", "medium", "high"], default="low",
                    help="추론 노력 (기본 low)")
    ap.add_argument("--system", default=SYSTEM)
    ap.add_argument("--tag", default="", help="사용량 로그용 작업 태그")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    prompt = build_prompt(a)
    names = ["gpt", "gemini"] if a.provider == "both" else [a.provider]
    if a.model and len(names) > 1: sys.exit("--model 은 단일 provider 에서만 사용")
    with cf.ThreadPoolExecutor() as ex:
        results = list(ex.map(lambda n: (n, *run(n, prompt, a)), names))
    for n, text, tin, tout, hit in results:
        if len(results) > 1: print(f"===== {n} =====")
        print(text)
        print(f"[{n} {'cache' if hit else f'in={tin} out={tout}'}]", file=sys.stderr)

if __name__ == "__main__":
    main()
