#!/usr/bin/env python3
"""Independent, standard-library-only exact check of the finite proof inputs.
No LP solver, floating-point arithmetic, external data, or random sampling.
Do not run with python -O (assertions implement verification).
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from functools import reduce
from operator import xor
from pathlib import Path
import json, sys, hashlib

if not __debug__:
    raise SystemExit('Assertions must remain enabled.')
root = Path(__file__).resolve().parent
U = tuple(range(8)); V = frozenset(range(7))
fours = list(combinations(U, 4)); triples = list(combinations(range(7), 3))
pairs = list(combinations(range(7), 2))
planes = [s for s in fours if reduce(xor,s,0)==0]
assert len(planes)==14
complement = lambda s: tuple(i for i in U if i not in s)
assert all(complement(s) in planes and (sum(s)-6)%2==0 for s in planes)
# All diagonal occupations and no off-diagonal contribution to k<4 RDM.
for k, count in [(1,7),(2,3),(3,1)]:
    assert all(sum(set(t)<=set(s) for s in planes)==count for t in combinations(U,k))
assert all(not set(s)&set(complement(s)) for s in planes)
# Reconstruct the entire Pauli twirl, independently of a precomputed basis.
twirl=defaultdict(int)
for a,b in product(U, repeat=2):
    for s in fours:
        images=[i^a for i in s]
        inv=sum(images[i]>images[j] for i,j in combinations(range(4),2))
        parity=inv+sum((i&b).bit_count() for i in s)
        # i**(4 popcount(a&b)) = 1 on a fourth wedge.
        twirl[tuple(sorted(images)),s]+=(-1)**parity
for s,t in product(fours,repeat=2):
    expected=32 if t in planes and (s==t or s==complement(t)) else 0
    assert twirl[s,t]==expected
print('PASS: all 4,900 Pauli-twirl entries, 14 planes, complement signs, and occupation counts')
# Independently reconstruct one-body compression using the unnormalised W basis.
reps=[s for s in planes if s<complement(s)]
blocks=[{s,complement(s)} for s in reps]
for i,j in product(U, repeat=2):
    for r,c in product(range(7),repeat=2):
        val=0
        for s in blocks[c]:
            if j not in s: continue
            rest=list(s); k=rest.index(j);rest.pop(k)
            if i in rest: continue
            l=sum(x<i for x in rest);rest.insert(l,i)
            if tuple(rest) in blocks[r]: val+=(-1)**(k+l)
        assert val==int(i==j and r==c)
print('PASS: 64 one-body matrix units (3,136 compressed entries)')
# Compute coefficients by direct sparse polynomial multiplication, not permutations.
A=[tuple(sorted(V-set(T))) for T in triples]
R=[[int(set(p)<=set(T)) for T in triples] for p in pairs]
ycb=[int(a in planes) for a in A]
assert all(sum(r[j]*ycb[j] for j in range(35))==1 for r in R)
poly=[]
for a in A:
    p={():1}
    for i in a:
        q=Counter()
        for mon,coef in p.items():
            for gap in range(i+1,8):q[tuple(sorted(mon+(gap,)))]+=coef
        p=q
    poly.append(p)
rows=list(combinations_with_replacement(range(1,8),4))
cert=json.loads((root/'dual_certificates.json').read_text())
assert len(rows)==len(cert)==210
for mon,vals in zip(rows,cert):
    z=list(map(F,vals)); assert len(z)==21
    w=[p.get(mon,0) for p in poly]
    assert all(sum(z[k]*R[k][j] for k in range(21))>=w[j] for j in range(35))
    assert sum(z)==sum(w[j]*ycb[j] for j in range(35))
print('PASS: 210 quartic coefficients; 7,350 rational inequalities; 210 equalities; 21 CB pair rows')
# Direct Pauli expectation sum on sorted diagonal Schmidt states.
# Unnormalised integer amplitudes, divided by squared norm per expectation.
def direct_purity(v):
    norm=sum(x*x for x in v)
    total=0
    for a,b,c in product(U, repeat=3):
        # Both X displacements must coincide. Pauli phase has modulus one;
        # the signed sum vanishes when that phase is imaginary.
        val=sum(v[x]*v[x^a]*(-1)**((x&(b^c)).bit_count()) for x in U)
        if ((a&b).bit_count()+(a&c).bit_count())%2: assert val==0
        total+=val**4
    return F(total,64*norm**4)
def formula(v):
    from math import prod
    p=[x*x for x in v]; norm=sum(p)
    return F(7*sum(x*x for x in p)**2-6*sum(x**4 for x in p)+168*sum(prod(p[i] for i in s) for s in planes)+1344*prod(v),norm**4)
for v in [(1,)*8,(8,7,6,5,4,3,2,1),(7,6,5,4,3,2,1,0),(3,3,2,2,2,1,1,0),(1,0,0,0,0,0,0,0)]:
    a=direct_purity(v); assert a==formula(v) and 0<a<=1
    print(f'PASS: exact CB purity {v} = {a}')
print('Certificate SHA256:',hashlib.sha256((root/'dual_certificates.json').read_bytes()).hexdigest())
print('All exact finite checks passed. Analytic proof and external Proposition 2 are separate obligations.')
