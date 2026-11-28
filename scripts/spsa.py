#!/usr/bin/env python3
"""SPSA tuner for Tianji search parameters (OpenBench-style update rule).

usage: spsa.py --engine BIN [--iters 2000] [--pairs 16] [--conc 16] [--tc 5+0.05]
               [--params a,b,c] [--state spsa_state.json]

Each iteration perturbs every tuned parameter by +-c_k, plays `pairs` game pairs
(plus vs minus engine) with fastchess, and moves theta by R_k * c_k * (W-L) * delta.
Progress is saved after every iteration so a run can be resumed.
"""
import argparse, json, os, random, re, subprocess, sys, tempfile

HOME = os.path.expanduser("~")
FC = os.environ.get("FASTCHESS", f"{HOME}/chess/fastchess/fastchess")
BOOK = f"{HOME}/chess/books/UHO_Lichess_4852_v1.epd"


def read_params(engine):
    out = subprocess.run([engine], input="uci\nquit\n", capture_output=True, text=True,
                         env={**os.environ, "TIANJI_TUNE": "1"}).stdout
    params = {}
    builtin = {"Hash", "Threads", "Move Overhead"}
    for m in re.finditer(r"option name (\S+) type spin default (-?\d+) min (-?\d+) max (-?\d+)", out):
        name, d, lo, hi = m.group(1), *map(int, m.groups()[1:])
        if name in builtin:
            continue
        params[name] = {"value": float(d), "min": lo, "max": hi, "c": max((hi - lo) / 20.0, 0.5)}
        # c is c_end; c_k = c_end * (iters / (k+1))^gamma is applied in the loop
    return params


def play(engine, plus, minus, pairs, conc, tc):
    opts = lambda vals: [f"option.{k}={int(round(v))}" for k, v in vals.items()]
    with tempfile.NamedTemporaryFile(suffix=".pgn") as pgn:
        cmd = [FC, "-engine", f"cmd={engine}", "name=plus", *opts(plus),
               "-engine", f"cmd={engine}", "name=minus", *opts(minus),
               "-each", f"tc={tc}", "option.Hash=8", "option.Threads=1",
               "-openings", f"file={BOOK}", "format=epd", "order=random", f"start={random.randint(1, 200000)}",
               "-repeat", "-games", "2", "-rounds", str(pairs), "-concurrency", str(conc),
               "-recover", "-pgnout", f"file={pgn.name}"]
        r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "TIANJI_TUNE": "1"})
        w = l = d = 0
        for m in re.finditer(r'\[White "(\w+)"\][\s\S]*?\[Result "([^"]+)"\]', open(pgn.name).read()):
            white, res = m.groups()
            if res == "1/2-1/2":
                d += 1
            elif (res == "1-0") == (white == "plus"):
                w += 1
            else:
                l += 1
        if w + l + d == 0:
            print(r.stdout[-2000:], r.stderr[-2000:], file=sys.stderr)
        return w, l, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--tc", default="5+0.05")
    ap.add_argument("--params", default="")
    ap.add_argument("--state", default="spsa_state.json")
    ap.add_argument("--R", type=float, default=0.002)
    args = ap.parse_args()

    if os.path.exists(args.state):
        st = json.load(open(args.state))
    else:
        params = read_params(args.engine)
        if args.params:
            keep = set(args.params.split(","))
            params = {k: v for k, v in params.items() if k in keep}
        st = {"k": 0, "params": params, "history": []}
    A = args.iters * 0.1
    alpha, gamma = 0.602, 0.101
    while st["k"] < args.iters:
        k = st["k"]
        plus, minus, delta, ck = {}, {}, {}, {}
        for name, p in st["params"].items():
            c_k = p["c"] * (args.iters / (k + 1)) ** gamma
            dlt = random.choice([-1, 1])
            plus[name] = min(p["max"], max(p["min"], p["value"] + c_k * dlt))
            minus[name] = min(p["max"], max(p["min"], p["value"] - c_k * dlt))
            delta[name], ck[name] = dlt, c_k
        w, l, d = play(args.engine, plus, minus, args.pairs, args.conc, args.tc)
        for name, p in st["params"].items():
            # OpenBench convention: c and R are the values at the END of the run.
            a = args.R * p["c"] ** 2 * (A + args.iters) ** alpha
            a_k = a / (k + 1 + A) ** alpha
            r_k = a_k / ck[name] ** 2
            p["value"] = min(p["max"], max(p["min"], p["value"] + r_k * ck[name] * (w - l) * delta[name]))
        st["k"] = k + 1
        st["history"].append([w, l, d])
        json.dump(st, open(args.state + ".tmp", "w"), indent=1)
        os.replace(args.state + ".tmp", args.state)
        vals = " ".join(f"{n}={p['value']:.1f}" for n, p in st["params"].items())
        print(f"iter {k + 1}: +{w} -{l} ={d} | {vals}", flush=True)


if __name__ == "__main__":
    main()
