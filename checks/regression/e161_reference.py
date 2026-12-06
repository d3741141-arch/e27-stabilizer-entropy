#!/usr/bin/env python3
"""Exact finite regressions for E161. Analytic proof in report. Uses Python
arbitrary precision integer Gaussian matrices and Fraction, no float assertions.
"""
from fractions import Fraction as F
from itertools import product, combinations_with_replacement
from functools import lru_cache
import numpy as np

def mul(A,B):
    a,b=A;c,e=B
    return a@c-b@e,a@e+b@c

def adj(A):return A[0].T,-A[1].T

def eye(d):return np.eye(d,dtype=object)

def diag(v):
    x=np.diag(np.array(v,dtype=object));return x,np.zeros_like(x)

def frame(d,shift):
    v=np.array([(i+shift)%3-1 for i in range(d)],dtype=object)
    w=np.array([((2*i+shift+1)%5)%3-1 for i in range(d)],dtype=object)
    m=int(v@v+w@w);assert m>0
    U=(m*eye(d)-2*(np.outer(v,v)+np.outer(w,w)),-2*(np.outer(w,v)-np.outer(v,w)))
    a,b=mul(U,adj(U));assert np.array_equal(a,m*m*eye(d)) and not np.any(b)
    return U,m

def rotate(A,U):return mul(mul(U,A),adj(U))

def labels(d):return list(product(range(d),repeat=2))

def left_pauli(A,a,b):
    d=A[0].shape[0]; idx=np.array([i^a for i in range(d)])
    sg=np.array([(-1)**((int(j)&b).bit_count()) for j in idx],dtype=object)[:,None]
    x,y=A[0][idx]*sg,A[1][idx]*sg
    z=(a&b).bit_count()%4
    return [(x,y),(-y,x),(-x,-y),(y,-x)][z]

@lru_cache(None)
def trace_indices(d):
    lab=labels(d);cols=np.tile(np.arange(d),(d*d,1));rows=np.array([[j^a for j in range(d)] for a,b in lab]);
    sr=[];si=[]
    for a,b in lab:
        z=(a&b).bit_count()%4
        signs=[(-1)**(((j^a)&b).bit_count()) for j in range(d)]
        sr.append([v*(1,0,-1,0)[z] for v in signs]);si.append([v*(0,1,0,-1)[z] for v in signs])
    return rows,cols,np.array(sr,dtype=object),np.array(si,dtype=object)

def pauli_coeff(A):
    d=A[0].shape[0];rows,cols,sr,si=trace_indices(d);x=A[0][rows,cols];y=A[1][rows,cols]
    assert not np.any(np.sum(x*si+y*sr,axis=1))
    return np.sum(x*sr-y*si,axis=1)

def pair_matrix(A):
    d=A[0].shape[0]
    # c[P,Q] = Tr(P N Q N), via direct N(QN) and signed trace.
    return np.array([pauli_coeff(mul(A,left_pauli(A,a,b))) for a,b in labels(d)],dtype=object)

def hmatrix(A):
    d=A[0].shape[0];p=pauli_coeff(A);lab=labels(d)
    h=np.zeros((d*d,d*d),dtype=object)
    for i,(a,b) in enumerate(lab):
        for j,(e,f) in enumerate(lab):
            exp=((a&b).bit_count()+(e&f).bit_count()-((a^e)&(b^f)).bit_count()+2*(b&e).bit_count())%4
            if exp%2==0:h[i,j]=p[i^j]*(1 if exp==0 else -1)
    return h

def G(A,den=1):
    d=A[0].shape[0];c=pair_matrix(A)
    assert np.array_equal(c,c.T)
    return F(int(np.sum(c**4)),d*d*den**8)

def phi(A,den=1):return F(int(np.sum(pauli_coeff(A)[1:]**4)),den**4)

def block(B,den,d,a):
    r=B[0].shape[0];x=a*den*eye(d);y=np.zeros_like(x);x[-r:,-r:]=B[0];y[-r:,-r:]=B[1]
    return x,y

def block_test(d,r,values,a,shift):
    B0=diag(values);U,m=frame(r,shift);B=rotate(B0,U);den=m*m
    g=G(block(B0,1,d,a))-G(block(B,den,d,a),den)
    rhs=G(B0)-G(B,den)+14*(d//r-1)*a**4*(phi(B0)-phi(B,den))
    assert g==rhs
    print('block identity d',d,'r',r,'values',values,'gap sign',(g>0)-(g<0),'PASS',flush=True)

def audit_general_K(d,values,shift):
    U,m=frame(d,shift);den=4*m*m;K=rotate(diag(values),U)
    p=pauli_coeff(K);h=hmatrix(K);c=pair_matrix(K);K2=mul(K,K);c2=pair_matrix(K2)
    assert np.array_equal(c,c.T) and np.array_equal(h,h.T)
    k2=int(sum(K2[0].diagonal()));x=c.diagonal();y=c2.diagonal()
    assert np.array_equal(2*np.sum(h*h,axis=1),d*(k2+x))
    assert np.array_equal(np.sum(c*c,axis=1),d*y)
    e=den*h-c
    assert all(v>=0 for v in e.diagonal()) and np.all(e*e<=e.diagonal()[:,None]*e.diagonal()[None,:])
    assert np.all(c*c<=x[:,None]*x[None,:])
    # Naive projection row identity (sum c^2=d*c_PP) fails with normalization.
    assert np.any(np.sum(c*c,axis=1)!=d*den**2*x)
    print('general K d',d,'two row identities, Gram pair minors and projector-identity failure PASS',flush=True)

def phi4_rank_table():
    d=4;P=[pauli_coeff(diag([1]*r+[0]*(d-r)))[1:] for r in (1,2,3)]
    for rs in combinations_with_replacement((1,2,3),4):
        val=int(np.sum(P[rs[0]-1]*P[rs[1]-1]*P[rs[2]-1]*P[rs[3]-1]))
        from math import prod
        bound=min(prod((4-r if (mask>>i)&1 else r) for i,r in enumerate(rs)) for mask in range(16) if mask.bit_count()%2)
        assert val==bound
    print('4D mixed Pauli rank table 15/15 exact PASS',flush=True)

def radius(d,r,b):
    m=d//r;q=F(r,d);gamma=(14-51*q)*(1-b)**8+14*b**4*(1-b)**4
    return min(gamma*m*r**3/F(16384*d**4),gamma*r**4/F(512*d**4),1-b)

def full_test(d,r,b,low,shift,small=False):
    # low are increments to b, common rational denominator; high level fixed 1.
    from math import lcm
    assert len(low)==r and min(low)>=0 and max(low)<=radius(d,r,b)
    values=[F(1)]*(d-r)+sorted([b+t for t in low],reverse=True)
    den=lcm(*(v.denominator for v in values));ints=[int(v*den) for v in values]
    N0=diag(ints)
    if small:
        # Complex rational rotation across the low subspace boundary.
        m=10001;ur=m*eye(d);ui=np.zeros_like(ur);i=d-r-1;j=d-r
        ur[i,i]=ur[j,j]=9999;ui[i,j]=ui[j,i]=200;U=(ur,ui)
        x,y=mul(U,adj(U));assert np.array_equal(x,m*m*eye(d)) and not np.any(y)
    else: U,m=frame(d,shift)
    N=rotate(N0,U);D=G(N0,den)-G(N,den*m*m)
    assert D>=0
    # Same support R for two-value base; compare actual perturbation of orbit gap.
    base=[F(1)]*(d-r)+[b]*r;bd=lcm(*(v.denominator for v in base));M0=diag([int(v*bd) for v in base]);M=rotate(M0,U)
    basegap=G(M0,bd)-G(M,bd*m*m)
    R=rotate(diag([0]*(d-r)+[1]*r),U);p=pauli_coeff(R)
    defect=d*r**3-F(int(np.sum(p**4)),m**8)
    gamma=(14-51*F(r,d))*(1-b)**8+14*b**4*(1-b)**4
    assert D>=gamma*defect/2
    assert basegap>=gamma*defect
    if small:
        assert 0<defect<=F(r**4,16)
        H=[i for i,z in enumerate(p) if 2*z*z>=r*r*m**4]
        assert len(H)==d//r
        assert all(i^j in H for i in H for j in H)
        assert all(((i//d)&(j%d)).bit_count()%2==(((i%d)&(j//d)).bit_count()%2) for i in H for j in H)
        # Known coordinate stabilizer projector for this near-coordinate rotation.
        dist2=2*(r-F(int(sum(R[0].diagonal()[-r:])),m*m))
        assert dist2<=4*defect/F((d//r)*r**3)
    print('full orbit d',d,'r',r,'b',b,'low max',max(low),'D>0',D>0,'small-defect fixture',small,'exact quantitative gap PASS',flush=True)

if __name__=='__main__':
    for args in [(4,2,[2,1],3,1),(8,2,[2,1],3,2),(8,4,[4,3,2,0],5,1),(16,4,[4,3,1,0],5,2),(16,8,[4,4,3,2,2,1,1,0],5,3)]:block_test(*args)
    for args in [(4,[4,2,0,0],1),(8,[4,3,2,1,0,0,0,0],2)]:audit_general_K(*args)
    phi4_rank_table()
    # Strictly nonuniform three-/multi-value low blocks, including rank-deficient endpoints.
    full_test(8,2,F(0),[F(1,2**25),F(0)],1)
    full_test(16,4,F(0),[F(1,2**24)]*2+[F(0)]*2,2)
    full_test(16,4,F(1,2),[F(1,2**32),F(1,2**32),F(0),F(0)],3)
    # Four different low values; analytic conclusion for arbitrary B of size 4 uses Sierant's published claim.
    full_test(16,4,F(0),[F(3,2**25),F(2,2**25),F(1,2**25),F(0)],4)
    full_test(16,4,F(0),[F(1,2**24)]*2+[F(0)]*2,1,small=True)
    print('example radius d16 r4 b0 =',radius(16,4,F(0)),flush=True)
    print('ALL E161 EXACT REGRESSIONS PASS')
