"""Hybrid student (distill5): one shared wave layer played SPAN times, then ONE small attention stage (ATT=1), in place of
SPAN Gemma layers. The wave layer carries the bulk of the context in its strings; the attention stage is there for the few
exact look-backs. Stage 2 (matching Gemma's next-word guesses) runs long, scores Gemma with the student in place every EVAL
steps, and saves the student each time. ATT, DA (attention width, 256), EVAL (500), SAVE (file) are the new settings.

One wave layer played many times: can a single wave layer, run SPAN times, stand in for SPAN Gemma layers in a row?

Gemma is run over text and the stream going into layer LAYER and coming out of layer LAYER+SPAN-1 is recorded. Two wave
students are trained on the same recording to make the same change to the stream:
  separate   SPAN different wave layers, one after another
  shared     ONE wave layer run SPAN times; before each pass every channel is turned and scaled by its own small number
             (K numbers per pass), which is all that tells the passes apart
Each is then put in Gemma in place of those layers and the whole model is scored on unseen text, next to Gemma as it is
and Gemma with those layers removed. The shared student is the one whose weights would stay in the processor's fast memory.

Second stage (this file, distill4): after the student has learned to copy the change to the stream, it is trained further
with the rest of Gemma running after it, so that Gemma's next-word guesses match what Gemma itself produces (LOSS2=guess), or its final
state number for number (LOSS2=state, which made things worse: 50.77 -> 72.32). Gemma's own weights stay frozen. The score is printed after each stage.

Usage: python3 distill4.py <model folder> <validation parquet> <train parquet>
Environment: LAYER (6)  SPAN (4)  K (192)  TOPK (0 = all channels active)  SHARES ("1": shared only)  STEPS2 (second-stage steps, 300)  BATCH2 (4)  LR2 (0.0003)  LOSS2 (guess | state)
             NTRAIN (300)  NVAL (24)  STEPS (600)  BATCH (8)  LR (0.002)  THREADS (4)
"""
import sys, os, math, time, torch, torch.nn as nn, torch.nn.functional as F, pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import wavelib
from transformers import AutoTokenizer, AutoModelForCausalLM
E = lambda k, d: type(d)(os.environ.get(k, d))
LAYER, K, TOPK, SPAN, SELECT = E("LAYER", 6), E("K", 192), E("TOPK", 0), E("SPAN", 4), E("SELECT", 1)
NTRAIN, NVAL, STEPS, BATCH, LR, T = E("NTRAIN", 300), E("NVAL", 24), E("STEPS", 600), E("BATCH", 8), E("LR", 0.002), 512
ATT, DA, EVAL, SAVE = E("ATT", 1), E("DA", 256), E("EVAL", 500), E("SAVE", "")
LOAD = E("LOAD", "")          # LOAD=file: start from a saved student and go straight to stage 2 (set STEPS=0)
N1 = E("N1", 300)          # stage 1 uses only the first N1 windows: on 1,200 windows it was unstable twice (0.50 and 0.73 of the change missed, against 0.21 on 300)
STEPS2, BATCH2, LR2, LOSS2 = E("STEPS2", 300), E("BATCH2", 4), E("LR2", 0.0003), E("LOSS2", "guess")          # LOSS2: "guess" = match next-word guesses, "state" = match the final state number for number
MEMS = [int(v) for v in E("SHARES", "1").split(",")]; MEM = 0          # MEM here means: 1 = one shared layer, 0 = separate layers
torch.set_num_threads(E("THREADS", 4)); torch.manual_seed(0)
mdir, valp, trainp = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval(); cfg = model.config; D = cfg.hidden_size
def say(*a): print(*a, flush=True)

def windows(path, n):
    rows = pq.read_table(path, columns=["text"]).column(0).to_pylist(); ids = []; i = 0
    while len(ids) < n * (T - 1) and i < len(rows): ids += tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids; i += 2000
    ids = torch.tensor(ids); return torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), ids[j * (T - 1):(j + 1) * (T - 1)]]) for j in range(min(n, len(ids) // (T - 1)))])

@torch.no_grad()
def record(ids, final=False):
    xs, ys, zs = [], [], []
    for i in range(0, len(ids), 8):
        o = model.model(ids[i:i + 8], output_hidden_states=True); hs = o.hidden_states; xs.append(hs[LAYER].clone()); ys.append((hs[LAYER + SPAN] - hs[LAYER]).clone())
        if final: zs.append(o.last_hidden_state.clone())
    return (torch.cat(xs), torch.cat(ys), torch.cat(zs)) if final else (torch.cat(xs), torch.cat(ys))

class Student(nn.Module):
    def __init__(s):
        super().__init__(); s.inp = nn.Linear(D, 2 * K); s.out = nn.Linear(2 * K, D)
        s.layers = nn.ModuleList([wavelib.WaveLayer2(K, bool(SELECT)) for _ in range(1 if MEM else SPAN)])
        s.use_att = False          # the attention stage joins in stage 2; training it from the start at stage 1's rate made stage 1 unstable (0.21 -> 0.50 missed)
        s.turns = nn.ParameterList([nn.Parameter(torch.ones(K, dtype=torch.cfloat)) for _ in range(SPAN)])
        if ATT:          # the attention stage: waves -> real numbers, one look-back over the window, a small mixing step, added to the output
            s.bridge = nn.Linear(2 * K, DA); s.n0, s.n1, s.n2 = nn.LayerNorm(DA), nn.LayerNorm(DA), nn.LayerNorm(DA); s.att = nn.MultiheadAttention(DA, 4, batch_first=True)
            s.ff = nn.Sequential(nn.Linear(DA, 2 * DA), nn.GELU(), nn.Linear(2 * DA, DA)); s.out2 = nn.Linear(DA, D); nn.init.zeros_(s.out2.weight); nn.init.zeros_(s.out2.bias)
            pos = torch.arange(T)[:, None] * torch.exp(-math.log(10000.0) * torch.arange(0, DA, 2) / DA)[None, :]; s.register_buffer("pe", torch.cat([pos.sin(), pos.cos()], -1))
            s.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), 1))
    def forward(s, x):
        x = x / torch.sqrt((x ** 2).mean(-1, keepdim=True) + 1e-6); z = wavelib.norm(torch.view_as_complex(s.inp(x).view(*x.shape[:-1], K, 2).contiguous()))
        for p in range(SPAN): z = s.layers[0 if MEM else p](z * s.turns[p])
        w = torch.view_as_real(z).flatten(-2); y = s.out(w)
        if ATT and s.use_att:
            n = w.shape[1]; h = s.n0(s.bridge(w)) + s.pe[:n]; a = s.n1(h); h = h + s.att(a, a, a, attn_mask=s.mask[:n, :n], need_weights=False)[0]; h = h + s.ff(s.n2(h)); y = y + s.out2(h)
        return y

t0 = time.time(); tr = windows(trainp, NTRAIN); va = windows(valp, NVAL); say(f"layers {LAYER} to {LAYER + SPAN - 1}: {len(tr)} training windows, {len(va)} held-out windows of {T} tokens")
model.requires_grad_(False); X, Y, Z = record(tr, True); XV, YV = record(va); zvar = Z.var().item(); ystd = Y.std().item(); say(f"recorded in {time.time() - t0:.0f} s; these layers change the stream by {ystd:.2f} (stream itself {X.std().item():.2f})")
MODE = "exact"
def hook(mod, args, kwargs, out):
    if MODE == "exact": return out
    h = args[0] if args else kwargs["hidden_states"]; new = h if MODE == "skip" else h + st(h) * ystd
    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
@torch.no_grad()
def score():
    tot = 0
    for i in range(0, len(va), 8): lg = model(va[i:i + 8]).logits; tot += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 8][:, 1:].reshape(-1), reduction="sum").item()
    return math.exp(tot / (len(va) * (T - 1)))
model.model.layers[LAYER].register_forward_hook(hook, with_kwargs=True)
def passthrough(mod, args, kwargs, out):          # the other layers of the span do nothing unless Gemma is being run as it is
    if MODE == "exact": return out
    h = args[0] if args else kwargs["hidden_states"]; return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
for l in range(LAYER + 1, LAYER + SPAN): model.model.layers[l].register_forward_hook(passthrough, with_kwargs=True)
st = None
for MEM in MEMS:
    MODE = 'exact'
    wavelib.TOPK = TOPK; torch.manual_seed(0); st = Student(); nw = sum(p.numel() * (2 if p.is_complex() else 1) for p in st.parameters())
    gw = sum(p.numel() for l in range(LAYER, LAYER + SPAN) for p in model.model.layers[l].parameters()); say(f"student ({'one shared wave layer run ' + str(SPAN) + ' times' if MEM else str(SPAN) + ' separate wave layers'}): {K} channels, {TOPK or K} active, {nw / 1e6:.2f}M numbers (the {SPAN} Gemma layers have {gw / 1e6:.2f}M)")
    if LOAD: st.load_state_dict(torch.load(LOAD)); st.use_att = True; say(f"loaded {LOAD}")
    opt = torch.optim.Adam(st.parameters(), lr=LR); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=max(STEPS, 2), pct_start=0.1)
    def heldout():
        with torch.no_grad(): return sum(F.mse_loss(st(XV[i:i + 8]), YV[i:i + 8] / ystd, reduction="sum").item() for i in range(0, len(XV), 8)) / (YV / ystd).pow(2).sum().item()
    t0 = time.time()
    for step in range(STEPS):
        idx = torch.randint(0, min(len(X), N1), (BATCH,)); loss = F.mse_loss(st(X[idx]), Y[idx] / ystd); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(st.parameters(), 1.0); opt.step(); sched.step()
        if step % 100 == 0 or step == STEPS - 1: say(f"step {step}: part of the change still missed: train {loss.item() / (Y[idx] / ystd).pow(2).mean().item():.3f}, held-out {heldout():.3f}  ({time.time() - t0:.0f} s)")

    res = {}
    for MODE in ("exact", "student", "skip"): res[MODE] = score(); say(f"Gemma with layers {LAYER}-{LAYER + SPAN - 1} {'as it is' if MODE == 'exact' else 'replaced by the wave student' if MODE == 'student' else 'removed'}: {res[MODE]:.2f} choices per token")
    s1 = res["student"]; say(f"after stage 1 (copy the change to the stream): {s1:.2f} choices per token")
    # stage 2: the rest of Gemma runs after the student; train the student so Gemma's final state comes out right
    opt = torch.optim.Adam(st.parameters(), lr=LR2); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS2, eta_min=LR2 * 0.1); t0 = time.time(); MODE = "student"; run = 0.0; st.use_att = True
    for step in range(STEPS2):
        idx = torch.randint(0, len(tr), (BATCH2,)); hf = model.model(tr[idx]).last_hidden_state
        if LOSS2 == "state": loss = F.mse_loss(hf, Z[idx]) / zvar
        else:          # compare the next-word guesses themselves, at 64 random places in each window
            pos = torch.randint(0, T, (BATCH2, 64)); bi = torch.arange(BATCH2)[:, None]
            with torch.no_grad(): tl = F.log_softmax(model.lm_head(Z[idx][bi, pos]), -1)
            loss = F.kl_div(F.log_softmax(model.lm_head(hf[bi, pos]), -1), tl, log_target=True, reduction="batchmean")
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(st.parameters(), 1.0); opt.step(); sched.step(); run = loss.item() if step == 0 else 0.98 * run + 0.02 * loss.item()
        if step and step % EVAL == 0:
            say(f"stage 2 step {step}: Gemma with the student in place: {score():.2f} choices per token  (running distance from Gemma's guesses {run:.1f}, {time.time() - t0:.0f} s)")
            if SAVE: torch.save(st.state_dict(), SAVE)
        if step % 100 == 0 or step == STEPS2 - 1: say(f"stage 2 step {step}: {'part of the final state missed' if LOSS2 == 'state' else 'distance from Gemma own next-word guesses'}: {loss.item():.4f}  ({time.time() - t0:.0f} s)")
    if SAVE: torch.save(st.state_dict(), SAVE)
    res["student"] = score(); say(f"after stage 2: {res['student']:.2f} choices per token")
    say(f"RESULT stage1={s1:.2f} shared={MEM} layers={LAYER}-{LAYER + SPAN - 1} K={K} TOPK={TOPK} numbers={nw} missed={heldout():.3f} exact={res['exact']:.2f} student={res['student']:.2f} skip={res['skip']:.2f}")
