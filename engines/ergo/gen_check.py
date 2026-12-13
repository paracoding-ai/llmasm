import subprocess,sys
E,M=sys.argv[1],sys.argv[2]; pr=[5,77,300,12,9,410,33,200,150,6,7,8,90,91,92,93,94,95,96,97]
NTH=__import__("os").environ.get("NTH","2")
def run(inp): return subprocess.run([E,M,NTH],input=inp+"Q\n",capture_output=True,text=True).stdout.splitlines()
o=run("G 0 12 0 1 0 %d %s\n"%(len(pr)," ".join(map(str,pr))))
gen=[int(l.split()[1]) for l in o if l.startswith("T ")]; print("gen",gen,[l for l in o if l.startswith("D")])
full=pr+gen[:-1]; o2=run("L 0 %d %s\n"%(len(full)," ".join(map(str,full))))
top=[int(l.split()[2]) for l in o2 if l.startswith("P ")]
print("greedy == argmax of L:", top[len(pr)-1:]==gen, top[len(pr)-1:])
# prefix reuse: two jobs, the second keeps 20 positions and continues
o3=run("G 0 1 0 1 0 %d %s\nG %d 11 0 1 0 1 %d\n"%(len(pr)," ".join(map(str,pr)),len(pr),gen[0]))
g3=[int(l.split()[1]) for l in o3 if l.startswith("T ")]; print("keep path:", g3==gen, g3)
