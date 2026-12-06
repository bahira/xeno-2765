import sys

bad = 0
n = 0
for line in open(sys.argv[1]):
    p = line.split()
    if not p:
        continue
    op = p[0]
    n += 1
    if op == "add":
        a, b, r = (int(x, 16) for x in p[1:4]); exp = a + b
    elif op == "sub":
        a, b, r = (int(x, 16) for x in p[1:4]); exp = a - b
    elif op == "mul":
        a, b, r = (int(x, 16) for x in p[1:4]); exp = a * b
    elif op == "mod":
        a, m, r = (int(x, 16) for x in p[1:4]); exp = a % m
    elif op == "gcd":
        a, b, r = (int(x, 16) for x in p[1:4])
        import math; exp = math.gcd(a, b)
    elif op == "div":
        a = int(p[1], 16); d = int(p[2]); r = int(p[3], 16); rem = int(p[4])
        if r != a // d or rem != a % d:
            bad += 1; print("FAIL div", p[:3]); continue
        continue
    elif op == "pow":
        a, e, m, r = (int(x, 16) for x in p[1:5]); exp = pow(a, e, m)
    else:
        continue
    if r != exp:
        bad += 1
        print("FAIL", op, p[1][:20], "...")
print(f"{n} cases, {bad} failures")
sys.exit(1 if bad else 0)
