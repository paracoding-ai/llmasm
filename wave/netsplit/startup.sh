#!/bin/bash
# [NETSPLIT-V1] start-up script of the 8 throwaway Spot machines: how long does one "swap partial results" round take?
# Rank 0 (10.150.0.201) collects one layer's partial output (2,816 floats = 11,264 bytes) from each of the other 7, then
# sends the combined result back to all 7 (a star exchange). A token of Gemma 4 26B needs about 60 such rounds.
# Results go to the serial port; the machine then waits and powers off (it also deletes itself after 30 minutes).
say() { sed 's/^/NET /' > /dev/ttyS0; }
cat > /tmp/net.py <<'PY'
import socket, time, os
ME = [l for l in os.popen("hostname -I").read().split() if l.startswith("10.150.0.2")][0]; R = int(ME.split(".")[-1]) - 201; N = 8; HUB = "10.150.0.201"; P = 5555; B = 11264; NR = 3000
def full(s, n):
    b = bytearray(n); v = memoryview(b); got = 0
    while got < n:
        k = s.recv_into(v[got:], n - got)
        if k == 0: raise SystemExit("closed")
        got += k
    return b
msg = b"\x01" * B
if R == 0:
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("0.0.0.0", P)); srv.listen(16); peers = {}
    while len(peers) < N - 1:
        c, a = srv.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); peers[full(c, 1)[0]] = c
    print("all", len(peers), "machines connected", flush=True); p = peers[1]
    for name, size in (("64 bytes", 64), ("11 KB", B)):
        t = []
        for i in range(2000): t0 = time.perf_counter(); p.sendall(bytes(size)); full(p, size); t.append(time.perf_counter() - t0)
        t.sort(); print(f"round trip to one machine, {name}: median {1e6 * t[len(t) // 2]:.0f} us, 90% {1e6 * t[int(.9 * len(t))]:.0f} us", flush=True)
    for c in peers.values(): c.sendall(bytes(64))
    t = []; ps = list(peers.values())
    for i in range(NR):
        t0 = time.perf_counter()
        for c in ps: full(c, B)
        for c in ps: c.sendall(msg)
        t.append(time.perf_counter() - t0)
    t.sort(); m = t[len(t) // 2]; q = t[int(.9 * len(t))]
    print(f"star exchange of 8 machines, 11 KB each way: median {1e6 * m:.0f} us, 90% {1e6 * q:.0f} us per round", flush=True)
    print(f"per token of the 26B (60 rounds): {60e3 * m:.1f} ms at the median round, {60e3 * q:.1f} ms at the 90% round", flush=True)
else:
    while True:
        try: s = socket.create_connection((HUB, P), timeout=5); break
        except Exception: time.sleep(0.5)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); s.settimeout(None); s.sendall(bytes([R]))
    if R == 1:
        for size in (64, B):
            for i in range(2000): full(s, size); s.sendall(bytes(size))
    full(s, 64)
    for i in range(NR): s.sendall(msg); full(s, B)
    print("rank", R, "done", flush=True)
PY
python3 - <<'PY' 2>&1 | say
print("python", __import__("sys").version.split()[0])
PY
timeout 600 python3 /tmp/net.py 2>&1 | say
echo "DONE" | say; sleep 300; poweroff
