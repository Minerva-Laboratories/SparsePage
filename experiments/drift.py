"""How sparse-attention error builds up through the layers: relative deviation of each layer's hidden state (at the decode
positions) from the full-attention run, and the final-token KL, for several schemes on NIAH contexts.
Reuses eval_dense.py's hooks (sparse attention in every full-attention layer).
    python experiments/drift.py MODEL OUT.jsonl L SCHEMES [TRIALS]"""
import json, os, sys

M, OUT, L, SCH = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
TR = int(sys.argv[5]) if len(sys.argv) > 5 else 5
sys.argv = [sys.argv[0], "--model", M, "--out", "/dev/null", "--n", "64", "--nkeys", "4", "--task", "niah", "--qchunk", "16"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_dense as ed
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

path = ed.resolve_model(M)
cfg = AutoConfig.from_pretrained(path)
tcfg = getattr(cfg, "text_config", cfg)
model = getattr(transformers, cfg.architectures[0]).from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sp",
                                                                      device_map=ed.dev).eval()
tok = AutoTokenizer.from_pretrained(path)
types = list(getattr(tcfg, "layer_types", None) or ["full_attention"] * tcfg.num_hidden_layers)
ed.FULL.update(i for i, x in enumerate(types) if x == "full_attention")
LR = os.environ.get("GLANCE_LAYERS")                              # "a-b": sparse only in layers a..b (inclusive), to weigh layers
if LR:
    lo, hi = map(int, LR.split("-"))
    ed.FULL.intersection_update(range(lo, hi + 1))
trials = ed.niah_trials(tok, ed.prose_text(), int(L), TR // 5 or 1, [0.1, 0.3, 0.5, 0.7, 0.9], 4, seed=1)[:TR]
E = 64
CAP = []
cands = [(n, m) for n, m in model.named_modules() if n.endswith("layers") and isinstance(m, torch.nn.ModuleList)
         and len(m) == tcfg.num_hidden_layers and "vision" not in n]
layers = cands[0][1]
for lyr in layers:
    lyr.register_forward_hook(lambda m, a, out: CAP.append((out[0] if isinstance(out, tuple) else out)[0, -E:].float()))
for d, i, ids, na in trials:
    x = torch.tensor(ids, device=ed.dev)[None, :-1]
    ref = None
    for s in ["exact"] + SCH.split(","):
        ed.STATE.update(scheme=s, bits=[])
        ed.PROBE = {} if s != "exact" else None
        CAP.clear()
        with torch.no_grad():
            o = model(input_ids=x, use_cache=False, logits_to_keep=E)
        hs = list(CAP)
        lp = torch.log_softmax(o.logits[0].float(), -1)
        if s == "exact":
            ref = (hs, lp)
            continue
        dev_ = [float(((a - b).norm(dim=-1) / b.norm(dim=-1)).mean()) for a, b in zip(hs, ref[0])]
        kl = float((ref[1].exp() * (ref[1] - lp)).sum(-1).mean())
        pr = {}
        for lyr, lst in sorted(ed.PROBE.items()):
            X = torch.cat(lst, 1)                                     # (11, n): W, W*, Delta, rel, far, W*Delta/|o|, W16, W128, Wpk, oracle W16, oracle Wpk
            far = X[4] > 0.5
            pr[lyr] = [float(v) for v in X.mean(1)] + [float(v) for v in (X[:, far].mean(1) if far.any() else X.mean(1) * float("nan"))] + [float(far.float().mean())]
        with open(OUT, "a") as f:
            f.write(json.dumps(dict(model=M, scheme=s, depth=d, trial=i, dev=dev_, kl=kl, probe=pr,
                                    exact_inputs=bool(os.environ.get("GLANCE_PROBE_EXACT")), layers=LR)) + "\n")
        print(f"depth {d} {s:14s} KL {kl:.4f} dev last {dev_[-1]:.4f}", flush=True)
print("DRIFT_DONE")
