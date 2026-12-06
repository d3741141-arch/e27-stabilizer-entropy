#!/usr/bin/env python3
'''Exact d=8 tests of the E165 log compression proof. Standard integer/Fraction
arithmetic (numpy object arrays only). Analytical proof applies to arbitrary
Hermitian logarithms; the 2^k samples avoid numerical logarithms entirely.'''
from fractions import Fraction as F
from itertools import combinations
from math import prod
import numpy as np
from verify_E162 import W,S4,idx4,det4,scale,conj,equal,direct_compress,tr,frob
from e161_reference import eye,frame,mul,adj,rotate,diag,G
from verify_E164 import wedge_action,star,hs
from verify_E162 import add
D=8; g=7
# W columns have norm sqrt(2). Direct exterior derivative of all matrix units.
def dgamma_unit(i,j):
    A=np.zeros_like(W)
    for b,s in enumerate(S4):
        if j not in s:continue
        pos=s.index(j);rest=s[:pos]+s[pos+1:]
        if i in rest:continue
        posi=sum(k<i for k in rest);t=tuple(sorted(rest+(i,)))
        A[idx4[t]]+=(-1)**(pos+posi)*W[b]
    return A
for i in range(D):
    for j in range(D):
        assert np.array_equal(W.T@dgamma_unit(i,j),int(i==j)*eye(g))
print('64 one-body matrix-unit compressions exact PASS: Pi dGamma(H) Pi = Tr(H)/2 Pi')

# Exact Pi matrix in the eigen-wedge basis, from independently formed minors.
def eigen_projector(U,m):
    V=np.zeros_like(W);J=V.copy()
    for a,t in enumerate(S4):
        for b,s in enumerate(S4):
            if not np.any(W[b]):continue
            x,y=det4(U,s,t);V[a]+=x*W[b];J[a]-=y*W[b]
    P=scale(mul((V,J),adj((V,J))),F(1,2*m**8))
    assert equal(mul(P,P),P) and tr(P)==g
    Z=P[0]**2+P[1]**2
    assert all(sum(Z[a])==P[0][a,a] for a in range(70))
    return P,Z

def sh(n):return (F(2)**n-F(2)**(-n))/2

def ch(n):return (F(2)**n+F(2)**(-n))/2

def logcheck(U,m,k,P,Z):
    assert sum(k)%2==0
    n=[sum(k[i] for i in s)-sum(k)//2 for s in S4];sv=list(map(sh,n));cv=list(map(ch,n));num=70
    assert all(sum(Z[a,b]*n[b] for b in range(num))==0 for a in range(num))
    h=[sv[i]/n[i] if n[i] else F(0) for i in range(num)]
    L=F(0);O=F(0);Ocenter=F(0);gap=F(0)
    for a in range(num):
        for b in range(num):
            le=(cv[a]-cv[b])**2
            term=n[a]*n[b]*(h[a]-h[b])**2
            assert le+term>=0 # exact scalar inequality in normalized log units; zero exponent term vanishes
            L+=Z[a,b]*le/2;O+=Z[a,b]*sv[a]*sv[b];Ocenter-=Z[a,b]*term/2;gap+=Z[a,b]*(le+term)/2
    assert O==Ocenter and L-O==gap and O>=0 and L>=O
    # independent raw Pauli/coordinate-wedge calculation
    v=[2**i for i in k];N=rotate(diag(v),U);den=m*m;det=prod(v);N2=mul(N,N)
    H=direct_compress(N,den);cf=tr(direct_compress(N2,den**2));Q=frob(H)
    AW=wedge_action(N,den);BW=scale(add(AW,star(AW)),F(1,2));CW=scale(add(AW,scale(star(AW),-1)),F(1,2));He=scale((W.T@BW[0],W.T@BW[1]),F(1,2));Ho=scale((W.T@CW[0],W.T@CW[1]),F(1,2));res=add(BW,scale((W@He[0],W@He[1]),-1))
    assert det*L==hs(res)/2 and det*O==frob(Ho)
    assert Q==cf/2+F(g,2)*det-det*(L-O)
    M=diag(v);cf0=tr(direct_compress(diag([x*x for x in v]),1));Q0=frob(direct_compress(M,1));assert cf0>=cf and Q0>=Q
    GN=G(N,den);G0=G(M);inv=7*sum(x**4 for x in v)**2-6*sum(x**8 for x in v);defect=inv+384*Q+144*cf-GN
    assert defect>=0 and G0-GN==336*(cf0-cf)+384*det*gap+defect>=0
    print('k=',k,'70 balanced kernel rows; 4900 scalar inequalities; exact L-O/physical identities PASS; odd positive:',O>0,flush=True)
    return O>0

spectra=[[7,6,5,4,3,2,1,0],[8,7,5,3,2,1,0,0],[6,5,3,3,3,3,2,1],[6,4,4,4,4,4,2,0],[4,4,4,4,1,1,1,1]]
# fix parity while retaining sort: explicit spectra have even totals
assert all(sum(k)%2==0 for k in spectra)
count=0;odds=0
for j in range(1,4):
    U,m=frame(8,j);P,Z=eigen_projector(U,m)
    for k in spectra:
        odds+=logcheck(U,m,k,P,Z);count+=1
print(f'ALL {count} exact complex cases PASS; {count*70} balanced kernel rows; {count*4900} exact scalar inequalities; {odds} nonzero odd terms')
