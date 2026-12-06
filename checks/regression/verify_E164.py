#!/usr/bin/env python3
"""Exact Hodge-gap and all-spectrum shifted-overlap regressions, d=8.
No floating point. Previous external rank-seven theorem is a premise of proof,
not proved by this finite script. General complex Hodge inequality unproved.
"""
from fractions import Fraction as F
from itertools import combinations
from math import prod
import numpy as np
from verify_E162 import W,S4,idx4,I,scale,add,conj,equal,tr,frob,direct_compress,det4
from e161_reference import diag,rotate,frame,mul,adj,G,eye
q=F(1,2);g=7;d=8
C=[idx4[tuple(i for i in range(d) if i not in s)] for s in S4]
signs=np.array([(-1)**(sum(s)-6) for s in S4],dtype=object)[:,None]

def star(A):return signs*A[0][C],-signs*A[1][C]

def hs(A):return sum(x*x for x in A[0].flat)+sum(y*y for y in A[1].flat)

def wedge_action(N,den):
    # Exact A(N) W, with W columns unnormalized (norm sqrt 2).
    R=np.zeros_like(W);J=np.zeros_like(W)
    for i,s in enumerate(S4):
        for j,t in enumerate(S4):
            if not np.any(W[j]):continue
            a,b=det4(N,s,t);R[i]+=a*W[j];J[i]+=b*W[j]
    return scale((R,J),F(1,den**4))

def shift(N,den,v):
    a=min(v);k=[x-a for x in v];K=(N[0]-den*a*eye(d),N[1]);
    C0=direct_compress(N,den); Ck=direct_compress(K,den)
    e=lambda j:sum(prod(t) for t in combinations(k,j))
    inv=g*a**4+q*g*a**3*e(1)+q*(d-2)/2*a*a*e(2)+q*a*e(3)
    assert tr(C0)==inv+tr(Ck)
    return tr(C0)

def check(U,m,v,kind):
    den=m*m;M=diag(v);N=rotate(M,U);N2=mul(N,N);M2=diag([x*x for x in v]);
    cf=shift(N2,den**2,[x*x for x in v]);cf0=shift(M2,1,[x*x for x in v]);
    assert cf<=cf0
    assert shift(N,den,v)<=shift(M,1,v)
    H=direct_compress(N,den);H0=direct_compress(M,1);Q=frob(H);Q0=frob(H0)
    B=scale(add(H,conj(H)),q);O=scale(add(H,scale(conj(H),-1)),q)
    assert Q==frob(B)+frob(O)
    # Independent exact exterior action: B_full W=(A W + J A W)/2.
    AW=wedge_action(N,den); assert equal(scale((W.T@AW[0],W.T@AW[1]),q),H)
    JW=star(AW);BW=scale(add(AW,JW),q);CW=scale(add(AW,scale(JW,-1)),q)
    assert equal(scale((W.T@BW[0],W.T@BW[1]),q),B)
    assert equal(scale((W.T@CW[0],W.T@CW[1]),q),O)
    # Project off W explicitly; divide squared HS by 2 for normalized W.
    res=add(BW,scale((W@B[0],W@B[1]),-1));L=q*hs(res);odd=frob(O)
    assert L>=0 and odd>=0
    b2=q*hs(BW);det=prod(v)
    assert b2==q*cf+q*g*det and L==b2-frob(B)
    assert Q==q*cf+q*g*det-L+odd
    assert Q0==q*cf0+q*g*det
    G0=G(M);GN=G(N,den)
    inv=7*sum(x**4 for x in v)**2-6*sum(x**8 for x in v)
    defect=inv+384*Q+144*cf-GN
    assert defect>=0 and G0==inv+384*Q0+144*cf0
    assert G0-GN==336*(cf0-cf)+384*(L-odd)+defect
    if kind=='real':assert odd==0 and GN<=G0
    # General complex condition is tested only, NOT assumed/proved.
    print(kind,'spectrum',v,'shift/Hodge/physical identities PASS; O>0',odd>0,'L>=O',L>=odd,'G0>=G',G0>=GN,flush=True)
    return odd

if __name__=='__main__':
    # Check that each coordinate plane wedge has positive complement sign
    # and J fixes W, using the full set of 70 wedges.
    assert equal(star((W,np.zeros_like(W))),(W,np.zeros_like(W)))
    v=np.array([1,-1,2,-2,1,0,1,-1],dtype=object);m=int(v@v);Ur=(m*eye(8)-2*np.outer(v,v),np.zeros((8,8),dtype=object))
    assert equal(mul(Ur,adj(Ur)),(m*m*eye(8),np.zeros((8,8),dtype=object)))
    spectra=[[11,9,7,6,5,3,2,1],[11,8,6,5,5,5,5,1],[10,6,6,6,6,4,2,1],[8,7,6,5,4,3,2,0]]
    for v in spectra:check(Ur,m,v,'real')
    odds=[]
    for j in range(1,4):
        U,m=frame(8,j)
        for v in spectra[:3]:odds.append(check(U,m,v,'complex'))
    assert any(z>0 for z in odds)
    print('ALL 13 E164 EXACT REGRESSIONS PASS; nonzero compressed odd term confirmed')
