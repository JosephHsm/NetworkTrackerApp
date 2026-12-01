"""pickle을 실행하지 않고 opcode만 읽어서 참조하는 전역 객체(모듈.이름) 목록을 낸다."""
import collections, pickletools, sys
f = open(sys.argv[1], "rb")
g = collections.Counter()
recent = collections.deque(maxlen=2)   # STACK_GLOBAL은 직전 두 문자열을 쓴다
n = 0
for op, arg, pos in pickletools.genops(f):
    n += 1
    if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"):
        recent.append(arg)
    elif op.name == "GLOBAL":
        g[arg.replace(" ", ".")] += 1
    elif op.name == "STACK_GLOBAL" and len(recent) == 2:
        g[f"{recent[0]}.{recent[1]}"] += 1
    elif op.name in ("REDUCE", "BUILD", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX"):
        g["<op>" + op.name] += 1
print("opcodes", n)
for k, v in g.most_common():
    print(v, k)
