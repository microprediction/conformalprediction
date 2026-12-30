"""Compare the score formula to exact multinomial enumeration for small partitions."""
from fractions import Fraction as F
from math import factorial
import itertools

def verify(w,n):
    excess=F(0)
    total=F(0)
    for c in itertools.product(range(n+1),repeat=len(w)):
        if sum(c)!=n:continue
        prob=F(factorial(n))
        for count,p in zip(c,w):prob*=p**count/factorial(count)
        total+=prob
        s=F(0)
        for i,p in enumerate(w):
            target=sum(w[:i])+p/2
            L=F(sum(c[:i]),n+1);R=L+F(c[i]+1,n+1)
            s+=p*(((L+R)/2-target)**2+(R-L)**2/12+p**2/12)
        excess+=prob*s
    assert total==1
    assert excess==(1+n*sum(x**3 for x in w))/(6*(n+1))
if __name__=='__main__':
    for n in range(1,9):
        for sizes in [(1,1),(1,5),(1,2,6),(3,5,2,1)]:
            verify([F(s,sum(sizes)) for s in sizes],n)
    print('32 rational enumerations of the rank-system risk agree exactly')
