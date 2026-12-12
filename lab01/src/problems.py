"""Twenty benchmark functions, in the order and domains of the assignment."""
from dataclasses import dataclass
import numpy as np

NAMES = ['Сфера','Розенброк','Растригин','Экли','Гриванк','Швефель','Леви','Захаров','Диксон—Прайс','Михалевич','Альпин № 1','Цин','Саломон','Стыблинский—Танг','Сумма квадратов','Изогнутая сигара','Различные степени','Диск','Счастливая кошка','HGBat']
BOUNDS = [(-100,100),(-5,10),(-5.12,5.12),(-32.768,32.768),(-600,600),(-500,500),(-10,10),(-5,10),(-10,10),(0,np.pi),(-10,10),(-500,500),(-100,100),(-5,5),(-10,10),(-100,100),(-1,1),(-100,100),(-20,20),(-15,15)]

@dataclass(frozen=True)
class Problem:
    variant: int
    dimension: int | None = None
    def __post_init__(self):
        if not 1 <= self.variant <= 20: raise ValueError('variant must be 1..20')
        if self.dimension is None: object.__setattr__(self,'dimension',5+self.variant%6)
        if self.dimension < 2: raise ValueError('dimension must be >=2')
    @property
    def name(self): return NAMES[self.variant-1]
    @property
    def bounds(self): return BOUNDS[self.variant-1]
    def evaluate(self, x):
        x=np.asarray(x,dtype=float)
        if x.ndim<1 or x.shape[-1]!=self.dimension: raise ValueError('wrong dimension')
        v=self.variant; d=self.dimension; i=np.arange(1,d+1); s=np.sum(x*x,axis=-1); t=np.sum(x,axis=-1)
        if v==1: return s
        if v==2: return np.sum(100*(x[...,1:]-x[...,:-1]**2)**2+(x[...,:-1]-1)**2,axis=-1)
        if v==3: return 10*d+np.sum(x*x-10*np.cos(2*np.pi*x),axis=-1)
        if v==4: return -20*np.exp(-.2*np.sqrt(s/d))-np.exp(np.mean(np.cos(2*np.pi*x),axis=-1))+20+np.e
        if v==5: return 1+s/4000-np.prod(np.cos(x/np.sqrt(i)),axis=-1)
        if v==6: return 418.9829*d-np.sum(x*np.sin(np.sqrt(np.abs(x))),axis=-1)
        if v==7:
            w=1+(x-1)/4
            return np.sin(np.pi*w[...,0])**2+np.sum((w[...,:-1]-1)**2*(1+10*np.sin(np.pi*w[...,:-1]+1)**2),axis=-1)+(w[...,-1]-1)**2*(1+np.sin(2*np.pi*w[...,-1])**2)
        if v==8:
            z=np.sum(.5*i*x,axis=-1); return s+z*z+z**4
        if v==9: return (x[...,0]-1)**2+np.sum(i[1:]*(2*x[...,1:]**2-x[...,:-1])**2,axis=-1)
        if v==10: return -np.sum(np.sin(x)*np.sin(i*x*x/np.pi)**20,axis=-1)
        if v==11: return np.sum(np.abs(x*np.sin(x)+.1*x),axis=-1)
        if v==12: return np.sum((x*x-i)**2,axis=-1)
        if v==13: return 1-np.cos(2*np.pi*np.sqrt(s))+.1*np.sqrt(s)
        if v==14: return .5*np.sum(x**4-16*x*x+5*x,axis=-1)
        if v==15: return np.sum(i*x*x,axis=-1)
        if v==16: return x[...,0]**2+1e6*np.sum(x[...,1:]**2,axis=-1)
        if v==17: return np.sum(np.abs(x)**(2+4*(i-1)/(d-1)),axis=-1)
        if v==18: return 1e6*x[...,0]**2+np.sum(x[...,1:]**2,axis=-1)
        if v==19: return np.abs(s-d)**.25+(.5*s+t)/d+.5
        if v==20: return np.sqrt(np.abs(s*s-t*t))+(.5*s+t)/d+.5
        raise AssertionError('unreachable')

def variant_number(n,q,y=26):
    if n<1 or q not in (0,1,2) or not 0<=y<=99: raise ValueError('invalid N, Q, Y')
    return 1+(17*n+7*q+y)%20
