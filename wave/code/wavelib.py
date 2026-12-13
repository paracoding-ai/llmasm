"""Building blocks of the wave model. Every value is a bank of oscillators: one complex number (amplitude and phase) per channel."""
import os, math, torch, torch.nn as nn


def cplx(*shape, scale=1.0):
    return nn.Parameter(torch.randn(*shape, dtype=torch.cfloat) * scale)


# FOURIER=1 replaces every dense matrix inside the layers with Fourier mixing; FOURIER=2 does the same in the word chords and the slot walker
FOURIER = int(os.environ.get("FOURIER", "0")); FDEPTH = int(os.environ.get("FDEPTH", "3"))
# BFLY=1 makes the Fourier mixing a learned butterfly transform (BDEPTH transforms per mixing step)
# FPARTS names which mixing steps become Fourier (default all): up, down, G, bind, self, C, W
FPARTS = set(os.environ.get("FPARTS", "up,down,G,bind,self,C,W").split(","))
BFLY = os.environ.get("BFLY", "0") == "1"; BDEPTH = int(os.environ.get("BDEPTH", "1"))


class Spectral(nn.Module):
    """A mixing step with no matrix: turn each channel by a learned phase and gain, take a Fourier transform, and repeat.
    Costs n log n instead of n squared, and learns (depth + 1) * n numbers instead of n squared."""
    def __init__(s, n_in, n_out, depth=None, zero=False):
        super().__init__()
        s.n, s.n_in, s.n_out = max(n_in, n_out), n_in, n_out; depth = depth or FDEPTH
        s.d = nn.Parameter(torch.polar(torch.ones(depth, s.n), torch.rand(depth, s.n) * 2 * math.pi))
        s.last = nn.Parameter(torch.zeros(n_out, dtype=torch.cfloat) if zero else torch.ones(n_out, dtype=torch.cfloat))

    def forward(s, x):
        if s.n_in < s.n: x = torch.nn.functional.pad(x, (0, s.n - s.n_in))
        for d in s.d: x = torch.fft.fft(x * d, norm="ortho")
        return x[..., :s.n_out] * s.last


class Butterfly(nn.Module):
    """A Fourier transform whose every step can be learned. A fast transform is log2(n) passes; in each pass channels are
    paired off and each pair is mixed by a 2x2 turn. Here those turns start out as the exact Fourier ones and are then
    trained. Costs n log n, like the transform itself, and learns 2 n log2(n) complex numbers per transform."""
    def __init__(s, n_in, n_out, depth=None, zero=False):
        super().__init__()
        s.n, s.n_in, s.n_out = max(n_in, n_out), n_in, n_out; depth = depth or BDEPTH; s.stages = []
        h = s.n // 2; ps = []
        for _ in range(depth):
            h = s.n // 2
            while h >= 1:
                w = torch.polar(torch.ones(h), -math.pi * torch.arange(h) / h).repeat(s.n // (2 * h), 1) * 0.5 ** 0.5
                one = torch.full_like(w, 0.5 ** 0.5)
                ps.append(torch.stack([one, one, w, -w])); s.stages.append(h); h //= 2
        s.m = nn.ParameterList([nn.Parameter(p + 0.02 * torch.randn_like(p)) for p in ps])
        s.last = nn.Parameter(torch.zeros(n_out, dtype=torch.cfloat) if zero else torch.ones(n_out, dtype=torch.cfloat))

    def forward(s, x):
        if s.n_in < s.n: x = torch.nn.functional.pad(x, (0, s.n - s.n_in))
        shp = x.shape
        for h, m in zip(s.stages, s.m):
            v = x.reshape(*shp[:-1], s.n // (2 * h), 2, h); a, b = v[..., 0, :], v[..., 1, :]
            x = torch.stack([m[0] * a + m[1] * b, m[2] * a + m[3] * b], -2).reshape(shp[:-1] + (s.n,))
        return x[..., :s.n_out] * s.last


# PHASE=1: every dense mixing matrix is restricted to pure turns (each entry has size 1 and only a learned phase), with one
# learned gain per output. Such a step needs no multiplications: add the turn to the incoming phase and look up the result.
# UNITAMP=1 additionally reduces the wave going into each mix to pure phase (every channel at full strength).
PHASE, UNITAMP = os.environ.get("PHASE", "0") == "1", os.environ.get("UNITAMP", "0") == "1"
# PHASEBITS=b (with PHASE=1): every turn is one of 2^b evenly spaced directions (b=2: four directions a quarter turn apart,
# 2 bits per weight). Training keeps a fine angle underneath and uses the nearest allowed direction in the forward pass.
PHASEBITS = int(os.environ.get("PHASEBITS", "0"))


class PhaseMix(nn.Module):
    def __init__(s, n_in, n_out):
        super().__init__()
        s.theta = nn.Parameter(torch.rand(n_in, n_out) * 2 * math.pi); s.gain = nn.Parameter(torch.full((n_out,), n_in ** -0.5))

    def forward(s, x):
        if UNITAMP: x = x / torch.sqrt(x.real ** 2 + x.imag ** 2 + 1e-8)
        th = s.theta
        if PHASEBITS: q = 2 * math.pi / (1 << PHASEBITS); th = th + (torch.round(th / q) * q - th).detach()
        return (x @ torch.polar(torch.ones_like(th), th)) * s.gain


def mixer(n_in, n_out, four, part=None):
    if PHASE and not four and not (part == "C" and CKIND == "diag"): return PhaseMix(n_in, n_out)
    if part == "C" and CKIND == "diag": return Turn(n_in)
    if not four or (part and part not in FPARTS): return cplx(n_in, n_out, scale=n_in ** -0.5)
    return Butterfly(n_in, n_out) if BFLY else Spectral(n_in, n_out)


def mix(x, M):
    return M(x) if isinstance(M, nn.Module) else x @ M


def norm(z):
    # the small constant sits inside the root so that a silent (all-zero) wave has a finite slope
    return z / torch.sqrt((z.real ** 2 + z.imag ** 2).mean(-1, keepdim=True) + 1e-8)


class Resonators(nn.Module):
    """Each channel is a string that rings at its own pitch and fades at its own rate, plucked by every
    incoming wave.  c_t = lam * c_{t-1} + x_t"""
    def __init__(s, K):
        super().__init__()
        s.decay = nn.Parameter(torch.linspace(-1.0, 4.0, K)); s.freq = nn.Parameter(torch.rand(K) * 2 * math.pi)

    def forward(s, x):
        Tn = x.shape[1]; d = torch.arange(Tn)[:, None] - torch.arange(Tn)[None, :]
        lag = d.clamp(min=0).float()[:, :, None]; m = (d >= 0).float()[:, :, None]
        kern = torch.polar(torch.sigmoid(s.decay)[None, None, :] ** lag * m, s.freq[None, None, :] * lag)
        return torch.einsum("tsk,bsk->btk", kern, x)


class SelectiveResonators(nn.Module):
    """Strings whose fading and turning depend on the incoming word: a word can make a string hold on, let go, or
    shift phase. Run as a scan, one step per word."""
    def __init__(s, K):
        super().__init__()
        s.decay = nn.Parameter(torch.linspace(-1.0, 4.0, K)); s.freq = nn.Parameter(torch.rand(K) * 2 * math.pi)
        s.fg = bool(FOURIER) and "G" in FPARTS
        # GCONJ=1: the word steers the strings through two Fourier mixes, one of the wave and one of its mirror image
        # (conjugate), plus an offset. Together they can express any linear steering, as the dense version can.
        s.gc = s.fg and os.environ.get("GCONJ", "0") == "1"
        if s.fg: s.G = (Butterfly if BFLY else Spectral)(K, K, zero=True)
        elif GRANK: s.G = nn.Sequential(nn.Linear(2 * K, GRANK), nn.Linear(GRANK, 2 * K)); nn.init.zeros_(s.G[1].weight); nn.init.zeros_(s.G[1].bias)
        else: s.G = nn.Linear(2 * K, 2 * K); nn.init.zeros_(s.G.weight); nn.init.zeros_(s.G.bias)
        if s.gc: s.Gc = (Butterfly if BFLY else Spectral)(K, K, zero=True); s.gbias = nn.Parameter(torch.zeros(2 * K))

    def forward(s, x):
        Bn, Tn, K = x.shape
        if s.gc: gz = s.G(x) + s.Gc(x.conj()); g = torch.cat([gz.real, gz.imag], -1) + s.gbias
        elif s.fg: gz = s.G(x); g = torch.cat([gz.real, gz.imag], -1)
        else: g = s.G(torch.view_as_real(x).flatten(-2))
        lam = torch.polar(torch.sigmoid(s.decay + g[..., :K]), s.freq + g[..., K:])
        c = torch.zeros(Bn, K, dtype=x.dtype); out = []
        for t in range(Tn):
            c = lam[:, t] * c + x[:, t]; out.append(c)
        return torch.stack(out, 1)


class BankResonators(nn.Module):
    """A wide bank of strings behind a narrow layer. The layer's wave (K channels) is spread over `bank` strings by a
    learned Fourier step, the strings ring (steered by the incoming word, also through Fourier steps), and the ringing is
    read back down to K channels. Strings are nearly free to run, so the bank can be many times wider than the layer."""
    def __init__(s, K, bank):
        super().__init__()
        s.bank = bank; s.up = Butterfly(K, bank); s.down = Butterfly(bank, K)
        s.decay = nn.Parameter(torch.linspace(-1.0, 5.0, bank)); s.freq = nn.Parameter(torch.rand(bank) * 2 * math.pi)
        s.G, s.Gc = Butterfly(bank, bank, zero=True), Butterfly(bank, bank, zero=True); s.gbias = nn.Parameter(torch.zeros(2 * bank))

    def forward(s, x):
        Bn, Tn, _ = x.shape; n = s.bank; u = norm(s.up(x))
        gz = s.G(u) + s.Gc(u.conj()); g = torch.cat([gz.real, gz.imag], -1) + s.gbias
        lam = torch.polar(torch.sigmoid(s.decay + g[..., :n]), s.freq + g[..., n:])
        c = torch.zeros(Bn, n, dtype=x.dtype); out = []
        for t in range(Tn):
            c = lam[:, t] * c + u[:, t]; out.append(c)
        return s.down(norm(torch.stack(out, 1)))


class Recall(nn.Module):
    """Pick out earlier waves by phase match: the ones that interfere constructively with the current wave are
    pulled forward. Position enters as a rotation at each channel's frequency."""
    def __init__(s, K, heads=4):
        super().__init__()
        s.Q, s.Kk, s.Vv = cplx(K, K, scale=K ** -0.5), cplx(K, K, scale=K ** -0.5), cplx(K, K, scale=K ** -0.5)
        s.freq = nn.Parameter(torch.exp(torch.linspace(math.log(3.0), math.log(0.003), K)))
        s.sharp = nn.Parameter(torch.tensor(4.0)); s.h = heads

    def forward(s, x):
        Bn, Tn, K = x.shape
        rot = torch.polar(torch.ones(Tn, K), torch.arange(Tn)[:, None] * s.freq[None, :])
        q = ((x @ s.Q) * rot).view(Bn, Tn, s.h, K // s.h).transpose(1, 2)
        k = ((x @ s.Kk) * rot).view(Bn, Tn, s.h, K // s.h).transpose(1, 2)
        v = (x @ s.Vv).view(Bn, Tn, s.h, K // s.h).transpose(1, 2)
        match = (q @ k.conj().transpose(-1, -2)).real * (s.sharp / math.sqrt(K // s.h))
        future = torch.triu(torch.ones(Tn, Tn, dtype=torch.bool), 1)
        w = match.masked_fill(future, float("-inf")).softmax(-1)
        return (w.to(v.dtype) @ v).transpose(1, 2).reshape(Bn, Tn, K)


# LEAN options, each removing matrices from the layer:
#   BINDKIND=diag   bind two waves directly, channel by channel (phases add), with only a learned turn per channel
#   CKIND=diag      carry the ringing forward with a learned turn per channel instead of a matrix
#   GRANK=r         the word steers the strings through a narrow waist of r numbers instead of a full matrix
BINDKIND, CKIND, GRANK = os.environ.get("BINDKIND", "full"), os.environ.get("CKIND", "full"), int(os.environ.get("GRANK", "0"))


class Turn(nn.Module):
    """A learned turn and gain per channel: the cheapest possible mixing step."""
    def __init__(s, K):
        super().__init__(); s.d = nn.Parameter(torch.polar(torch.ones(K), torch.rand(K) * 2 * math.pi))

    def forward(s, x): return x * s.d


class Bind(nn.Module):
    """Two views of a wave multiplied together: phases add, amplitudes multiply. The model's only nonlinear step."""
    def __init__(s, K, four=None, part=None):
        super().__init__()
        four = FOURIER >= 2 if four is None else four
        # BINDKIND=conv: bind by convolution, done with Fourier transforms. Every channel of the result collects the products of
        # ALL pairs of channels whose positions add up to it: K*K pair products for the price of three transforms.
        # BINDKIND=convcorr: the same, but the layer's first bind uses correlation (positions subtract), which undoes a convolution.
        s.kind = BINDKIND if part in ("bind", "self") else os.environ.get("WBIND", "full") if part == "walk" else "full"
        if s.kind != "full": s.A, s.B = Turn(K), Turn(K)
        else: s.A, s.B = mixer(K, K, four, part), mixer(K, K, four, part)

        s.corr = s.kind == "convcorr" and part == "bind"

    def forward(s, a, b):
        if s.kind in ("conv", "convcorr"):
            fa, fb = torch.fft.fft(s.A(a), norm="ortho"), torch.fft.fft(s.B(b), norm="ortho")
            return norm(torch.fft.ifft((fa.conj() if s.corr else fa) * fb, norm="ortho"))
        return norm(mix(a, s.A) * mix(b, s.B))


class WaveLayer(nn.Module):
    def __init__(s, K, select=False, recall=False):
        super().__init__()
        s.res = SelectiveResonators(K) if select else Resonators(K)
        s.bind = Bind(K, FOURIER >= 1, "bind"); s.C = mixer(K, K, FOURIER, "C")
        s.recall = Recall(K) if recall else None

    def forward(s, x):
        c = norm(s.res(x))
        out = x + s.bind(c, x) + mix(c, s.C)
        if s.recall is not None: out = out + norm(s.recall(x))
        return norm(out)


class Gate(nn.Module):
    """Amplitude gate: each channel passes only the part of its amplitude above a learned threshold; phase is untouched."""
    def __init__(s, K):
        super().__init__(); s.b = nn.Parameter(torch.full((K,), -0.3))

    def forward(s, z):
        a = torch.sqrt(z.real ** 2 + z.imag ** 2 + 1e-8); return z * (torch.relu(a + s.b) / a)


# TOPK=k: before every mixing step only the k strongest channels of the wave are kept and the rest are silenced, so every
# matrix step works on a mostly silent input and an engine can skip the silent channels.
TOPK = int(os.environ.get("TOPK", "0"))


def quiet(z):
    if not TOPK or TOPK >= z.shape[-1]: return z
    a = z.real ** 2 + z.imag ** 2; th = torch.topk(a, TOPK, dim=-1).values[..., -1:]
    return z * (a >= th)


class WaveLayer2(nn.Module):
    """A richer layer. Besides binding what is ringing with the new word, what is ringing is bound with itself (so earlier
    words can combine with each other directly), and the result passes through a wider gated mixing step."""
    def __init__(s, K, select=False, recall=False, widen=2):
        super().__init__()
        bank = int(os.environ.get("BANK", "0"))
        s.res = BankResonators(K, bank) if bank else SelectiveResonators(K) if select else Resonators(K)
        s.bind, s.self_bind = Bind(K, FOURIER >= 1, "bind"), Bind(K, FOURIER >= 1, "self"); s.C = mixer(K, K, FOURIER, "C")
        s.recall = Recall(K) if recall else None
        s.W1, s.W2, s.gate = mixer(K, widen * K, FOURIER, "W"), mixer(widen * K, K, FOURIER, "W"), Gate(widen * K)

    def forward(s, x):
        c = norm(s.res(x)); cq, xq = quiet(c), quiet(x)
        out = x + s.bind(cq, xq) + s.self_bind(cq, cq) + mix(cq, s.C)
        if s.recall is not None: out = out + norm(s.recall(x))
        out = norm(out)
        return norm(out + mix(quiet(s.gate(mix(quiet(out), s.W1))), s.W2))


class WaveStack(nn.Module):
    """Layers working at width `inner`, entered and left at the word-wave width K."""
    def __init__(s, K, inner, L, select=False, recall=False, rich=False):
        super().__init__()
        s.up = mixer(K, inner, FOURIER, "up"); s.down = mixer(inner, K, FOURIER, "down")
        s.layers = nn.ModuleList([(WaveLayer2 if rich else WaveLayer)(inner, select, recall) for _ in range(L)])

    def forward(s, x):
        x = norm(mix(x, s.up))
        for l in s.layers: x = l(x)
        return norm(mix(x, s.down))


class TransformerStack(nn.Module):
    """An ordinary transformer working on the same waves, read as 2K plain numbers. For comparison only."""
    def __init__(s, K, L, T):
        super().__init__()
        d = 2 * K; s.pos = nn.Embedding(T, d); nn.init.normal_(s.pos.weight, std=d ** -0.5)
        s.blocks = nn.ModuleList([nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, batch_first=True, norm_first=True) for _ in range(L)])
        s.ln = nn.LayerNorm(d)

    def forward(s, x):
        Tn = x.shape[1]; h = torch.view_as_real(x).flatten(-2) + s.pos(torch.arange(Tn))
        mask = torch.triu(torch.ones(Tn, Tn, dtype=torch.bool), 1)
        for b in s.blocks: h = b(h, src_mask=mask)
        h = s.ln(h); return norm(torch.view_as_complex(h.reshape(*h.shape[:-1], -1, 2).contiguous()))
