#!/usr/bin/env python3
"""Exact Gaussian-rational regression, d=8. No floating arithmetic.
Analytic proof is in 00_DOCS. e161_reference.py supplies independent Pauli traces.
"""
import numpy as np
from itertools import combinations, permutations, product
from math import prod
from fractions import Fraction as F
from e161_reference import mul,adj,diag,frame,rotate,G,eye
D=8
q=F(1,2)
S4=list(combinations(range(D),4))
planes={}
for s in S4:
    if s[0]^s[1]^s[2]^s[3]==0:
        L=tuple(sorted(s[0]^i for i in s))
        planes.setdefault(L,[]).append(s)
Ls=sorted(planes); assert len(Ls)==7 and all(len(planes[L])==2 for L in Ls)
W=np.zeros((len(S4),7),dtype=object); idx4={s:i for i,s in enumerate(S4)}
for j,L in enumerate(Ls):
    for s in planes[L]:W[idx4[s],j]=1
    s=planes[L][0]; assert tuple(i for i in range(D) if i not in s)==planes[L][1]
    assert (sum(s)-6)%2==0
# Each coordinate triple occurs in exactly one affine plane; pair in 3.
for k,target in [(1,7),(2,3),(3,1)]:
    assert all(sum(set(T)<=set(s) for L in Ls for s in planes[L])==target for T in combinations(range(D),k))

def zero(n=7):return np.zeros((n,n),dtype=object),np.zeros((n,n),dtype=object)
def scale(A,c):return A[0]*c,A[1]*c
def add(*args):
    return sum(a[0] for a in args),sum(a[1] for a in args)
def conj(A):return A[0],-A[1]
def equal(A,B):return np.array_equal(A[0],B[0]) and np.array_equal(A[1],B[1])
def tr(A):
    assert sum(A[1].diagonal())==0
    return sum(A[0].diagonal())
def ip(A,B):return tr(mul(A,B))
def frob(A):return ip(A,A)
I=(eye(7),np.zeros((7,7),dtype=object))

def ann(X,S,u):
    T=list(combinations(range(D),len(S[0])-1));idx={s:i for i,s in enumerate(T)}
    R=np.zeros((len(T),7),dtype=object);J=R.copy()
    for i,s in enumerate(S):
        for pos,k in enumerate(s):
            j=idx[s[:pos]+s[pos+1:]];sg=(-1)**pos
            R[j]+=sg*(u[0][k]*X[0][i]+u[1][k]*X[1][i]);J[j]+=sg*(u[0][k]*X[1][i]-u[1][k]*X[0][i])
    return (R,J),T

def moments(U,m):
    out={}
    for k in range(1,5):
        for ids in combinations(range(4),k):
            X=(W,np.zeros_like(W));S=S4
            for j in ids:X,S=ann(X,S,(U[0][:,j],U[1][:,j]))
            A=mul(adj(X),X);out[ids]=scale(A,F(1,m**(2*k)))
    return out

def check_moments(A):
    for i in range(4):assert equal(A[(i,)],I)
    for e in combinations(range(4),2):
        assert tr(A[e])==3 and equal(A[e],conj(A[e]))
    for T in combinations(range(4),3):
        C=A[T]; assert tr(C)==1
        assert equal(add(*(A[e] for e in combinations(T,2))),add(I,C,conj(C)))
    E=A[(0,1,2,3)];assert 0<=tr(E)<=1
    assert equal(add(*(A[e] for e in combinations(range(4),2)),*(scale(A[T],-1) for T in combinations(range(4),3)),E),add(scale(I,2),conj(E)))

# independent direct wedge^4 compression using 4x4 determinants of N.
def cprod(a,b):return a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]
perms=[(p,(-1)**sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))) for p in permutations(range(4))]
def det4(N,s,t):
    a=b=0
    for p,sg in perms:
        z=(1,0)
        for i in range(4):z=cprod(z,(N[0][s[i],t[p[i]]],N[1][s[i],t[p[i]]]))
        a+=sg*z[0];b+=sg*z[1]
    return a,b

def direct_compress(N,den):
    R,J=zero()
    for i,L in enumerate(Ls):
        for j,M in enumerate(Ls):
            for s in planes[L]:
                for t in planes[M]:
                    a,b=det4(N,s,t);R[i,j]+=a;J[i,j]+=b
    return scale((R,J),q/den**4)

def compress_from_moments(A,a,k):
    # signed differences k_i (positive or negative), polynomial valid for all signs
    result=scale(I,a**4+q*a**3*sum(k))
    for j in range(2,5):
        for T in combinations(range(4),j):result=add(result,scale(A[T],q*a**(4-j)*prod(k[i] for i in T)))
    return result

def complement_mixture(A,a,k):
    # N=aI-K. Independent Bernoulli subsets with probabilities k_i/a.
    assert a>0 and all(0<=x<=a for x in k)
    R=zero()
    for mask in range(16):
        T=tuple(i for i in range(4) if mask>>i&1)
        p=prod((F(k[i],a) if i in T else 1-F(k[i],a)) for i in range(4))
        if len(T)==0:B=I
        elif len(T)==1:B=scale(I,q)
        else:B=scale(conj(A[T]),q)
        R=add(R,scale(B,p*a**4))
    return R

matchings=[[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]]

def pair_test(A,w):
    X=add(*(scale(A[e],w[e]) for group in matchings for e in group))
    b=[sum(w[e] for e in group) for group in matchings]
    assert tr(X)==3*sum(b)
    bound=3*sum(x*x for x in b)+2*sum(b[i]*b[j] for i,j in combinations(range(3),2))
    assert frob(X)<=bound
    return bound-frob(X)

def fixtures(U,m,values,a,A,A0):
    k=[x-a for x in values[:4]]
    assert all(x>=0 for x in k) or all(x<=0 for x in k)
    assert values[4:]==[a]*4
    N0=diag(values);N=rotate(N0,U);den=m*m
    C=compress_from_moments(A,a,k);C0=compress_from_moments(A0,a,k)
    assert equal(C,direct_compress(N,den)) and equal(C0,direct_compress(N0,1))
    if all(x<=0 for x in k) and a>0:assert equal(C,complement_mixture(A,a,[-x for x in k]))
    Q,Q0=frob(C),frob(C0);assert Q<=Q0 and tr(C)<=tr(C0)
    N2=mul(N,N);N02=mul(N0,N0);cf=tr(direct_compress(N2,den**2));cf0=tr(direct_compress(N02,1));assert cf<=cf0
    G0=G(N0);GN=G(N,den);assert G0>=GN
    assert G0-GN>=6*D*D*(Q0-Q)+18*D*(cf0-cf)
    # check exact spectral term and nonnegative defect for both matrices
    inv=7*sum(x**4 for x in values)**2-6*sum(x**8 for x in values)
    assert G0==inv+6*D*D*Q0+18*D*cf0
    assert inv+6*D*D*Q+18*D*cf>=GN
    # Sorted reference, or translated sorted reference; plane support and permutation
    # within four addresses is affine on two bits and leaves G invariant.
    assert G(diag(sorted(values,reverse=True)))==G0
    print('spectrum',values,'Q/overlap/G exact PASS; gap>0',G0>GN,flush=True)

if __name__=='__main__':
    U0=(eye(8),np.zeros((8,8),dtype=object));A0=moments(U0,1);check_moments(A0)
    for group in matchings:assert equal(A0[group[0]],A0[group[1]])
    for shift in [1,2,3]:
        U,m=frame(8,shift);A=moments(U,m);check_moments(A)
        for wv in [[1,2,3,4,5,6],[1,1,1,1,1,1],[0,2,0,3,0,5],[7,0,3,0,1,2]]:
            w=dict(zip(combinations(range(4),2),wv));assert pair_test(A0,w)==0;pair_test(A,w)
        print('four-mode Hodge identities and weighted pair inequality frame',shift,'PASS',flush=True)
        if shift==1:
            cross=ip(A[(0,1)],A[(0,2)])
            print('auxiliary cross pair trace',cross,'CB 1',flush=True)
            assert cross>1
        vals=[([0,1,3,4,5,5,5,5],5),([1,2,3,4,5,5,5,5],5),([9,7,5,3,2,2,2,2],2),([8,5,3,1,0,0,0,0],0)] if shift==1 else ([([1,2,4,6,6,6,6,6],6),([9,8,6,4,4,4,4,4],4)] if shift==2 else [([0,1,2,3,7,7,7,7],7),([7,5,4,3,1,1,1,1],1)])
        for v,a in vals:fixtures(U,m,v,a,A,A0)
    print('ALL E162 EXACT REGRESSIONS PASS')
