"""Write a trained slot-built wave model (train.py) as one flat file of 32-bit numbers for the C / assembly engine.
Covers: letters in, code out (or letters out), wave body, with or without input-dependent strings and the richer layer."""
import sys, struct, json, os, torch, numpy as np
ck = torch.load(sys.argv[1], weights_only=False); st, cfg = ck["state"], ck["cfg"]
assert cfg["IN"] == "slot" and cfg["OUT"] in ("slot", "code") and not cfg["RECALL"], "not covered by the engine"
K, N, L, DEC = cfg["K"], cfg["INNER"], cfg["LAYERS"], cfg["DEC"]; SEL, RICH = int(cfg["SELECT"]), int(cfg["RICH"]); XF = int(cfg["MODEL"] == "xf"); FOUR, FDEPTH = 0 if XF else int(cfg.get("FOURIER", 0)), int(cfg.get("FDEPTH", 3)); assert FOUR < 2, "Fourier word chords and walker are not in the engine yet"
BK, CK, GRANK = cfg.get("BINDKIND", os.environ.get("BINDKIND", "full")), cfg.get("CKIND", os.environ.get("CKIND", "full")), int(cfg.get("GRANK", os.environ.get("GRANK", "0")))
assert BK in ("full", "diag") and not int(cfg.get("BANK", 0)), "not covered by the engine"
TOPK = int(cfg.get("TOPK", os.environ.get("TOPK", "0"))); assert not int(cfg.get("PHASE", os.environ.get("PHASE", "0"))), "not covered by the engine"
BFLY, BDEPTH, GCONJ = int(cfg.get("BFLY", 0)), int(cfg.get("BDEPTH", 1)), int(cfg.get("GCONJ", 0)); parts = cfg.get("FPARTS", "up,down,G,bind,self,C,W").split(",")
MASK = sum(b for nm, b in dict(up=1, down=2, G=4, bind=8, self=16, C=32, W=64).items() if nm in parts) if FOUR else 0; o = cfg["OUT"]; kind = int(o == "code")
Ain, Pin = st["ch.slot.C"].shape[0], cfg["SLOTS"] + 1; Aout, Pout = st["ch.%s.C" % o].shape[0], st["walk.slotwave"].shape[0]
out = open(sys.argv[2], "wb"); out.write(struct.pack("<23i", Ain, K, N, L, DEC, Pin, SEL, RICH, kind, Aout, Pout, FOUR, FDEPTH, BFLY, BDEPTH, GCONJ, MASK, XF, cfg["T"], int(BK == "diag"), int(CK == "diag"), GRANK, TOPK))
def w(t): out.write(np.ascontiguousarray(t.detach().numpy(), dtype="<f4").tobytes())
QB = int(os.environ.get("QBITS", "0"))      # QBITS=8: round every matrix to 8-bit numbers (one scale per output channel) to test what that costs
def q(t):
    if not QB or t.dim() != 2 or min(t.shape) < 16: return t
    lv = 2 ** (QB - 1) - 1; sc = torch.view_as_real(t).abs().amax(dim=(0, 2)).clamp(min=1e-12) / lv if t.is_complex() else t.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / lv
    if t.is_complex(): return torch.view_as_complex((torch.view_as_real(t) / sc[None, :, None]).round() * sc[None, :, None])
    return (t / sc).round() * sc
def wc(t): t = q(t); w(t.real); w(t.imag)
def wm(name, part):
    # a mixing step: a dense matrix, the turns of a plain Fourier mix, or the learned 2x2 turns of a butterfly
    if (part in ("bind", "self") and BK == "diag") or (part == "C" and CK == "diag"): wc(st[name + ".d"])        # a turn per channel
    elif not (FOUR and part in parts): wc(st[name])
    elif BFLY:
        i = 0
        while "%s.m.%d" % (name, i) in st: wc(st["%s.m.%d" % (name, i)]); i += 1
        wc(st[name + ".last"])
    else: wc(st[name + ".d"]); wc(st[name + ".last"])
def chords(p, P):
    w(st[p + "C"][..., 0]); w(st[p + "C"][..., 1]); wc(torch.polar(torch.ones(P, K), torch.arange(P)[:, None] * st[p + "slotfreq"][None, :]))
chords("ch.slot.", Pin); wc(st["ch.slot.chord.A"]); wc(st["ch.slot.chord.B"])
if XF:
    # an ordinary transformer body, exported only so its speed can be measured in the same engine
    w(st["body.pos.weight"])
    for l in range(L):
        p = "body.blocks.%d." % l
        for nm in ("self_attn.in_proj_weight", "self_attn.in_proj_bias", "self_attn.out_proj.weight", "self_attn.out_proj.bias", "linear1.weight", "linear1.bias",
                   "linear2.weight", "linear2.bias", "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"): w(st[p + nm])
    w(st["body.ln.weight"]); w(st["body.ln.bias"])
else:
    wm("body.up", "up"); wm("body.down", "down")
    for l in range(L):
        p = "body.layers.%d." % l
        w(st[p + "res.decay"]); w(st[p + "res.freq"])
        if SEL and FOUR and "G" in parts:
            wm(p + "res.G", "G")
            if GCONJ: wm(p + "res.Gc", "G"); w(st[p + "res.gbias"])
        elif SEL and GRANK: w(st[p + "res.G.0.weight"]); w(st[p + "res.G.0.bias"]); w(st[p + "res.G.1.weight"]); w(st[p + "res.G.1.bias"])
        elif SEL: w(q(st[p + "res.G.weight"])); w(st[p + "res.G.bias"])
        wm(p + "bind.A", "bind"); wm(p + "bind.B", "bind"); wm(p + "C", "C")
        if RICH: wm(p + "self_bind.A", "self"); wm(p + "self_bind.B", "self"); wm(p + "W1", "W"); wm(p + "W2", "W"); w(st[p + "gate.b"])
wc(st["walk.D1"]); wc(st["walk.D2"]); wc(st["walk.D3"]); wc(st["walk.slotwave"])
for j in range(DEC - 1): wc(st["walk.dec.%d.A" % j]); wc(st["walk.dec.%d.B" % j])
w(st["walk.bias"]); w((torch.exp(st["rawtemp"]) if cfg.get("GAIN") == "exp" else st["rawtemp"]).reshape(1))
if kind:
    chords("ch.code.", Pout); cj = json.load(open(sys.argv[3], encoding="utf-8")); sizes = [2 ** b for b in cj["bits"]]
    out.write(struct.pack("<%di" % Pout, *sizes))
    with open(sys.argv[2] + ".words", "w", encoding="utf-8") as f:
        for wd, sl in zip(cj["words"], cj["slots"]): f.write(" ".join(map(str, sl)) + " " + wd + "\n")
out.close(); open(sys.argv[2] + ".letters", "w", encoding="utf-8").write("".join(ck["letters"]))
print("wrote", sys.argv[2], "%.2f MB" % (os.path.getsize(sys.argv[2]) / 1e6), dict(K=K, inner=N, layers=L, select=SEL, rich=RICH, out=o, fourier=FOUR, kind="transformer" if XF else ("butterfly" if BFLY else "plain") if FOUR else "dense", parts=",".join(parts) if FOUR else "", lean=dict(bind=BK, carry=CK, waist=GRANK), active=TOPK))
