"""Synthetic release planning instance; integer cost in 10k RUB, duration in workdays."""
from dataclasses import dataclass
from pathlib import Path
import csv, json, random

MODULES = [
 ('Аккаунт', ['Регистрация','Вход и сессии','Восстановление пароля','Двухфакторный вход','Роли пользователей','Аудит входов']),
 ('Каталог', ['Карточки объектов','Поиск','Фильтры','Избранное','Рекомендации','Расширенный поиск']),
 ('Заказы', ['Создание заказа','Корзина','Оплата','История заказов','Возвраты','Промокоды']),
 ('Коммуникации', ['Центр сообщений','Email-уведомления','Push-уведомления','Настройки подписок','Шаблоны писем','Дайджест']),
 ('Аналитика', ['Сбор событий','Панель метрик','Экспорт отчётов','Воронки','Когорты','Плановые отчёты']),
 ('Администрирование', ['Консоль администратора','Управление справочниками','Модерация','Журнал действий','Массовый импорт','Резервное копирование']),
]
# Within each six-feature module: prerequisites precede dependants.
LOCAL_DEPS = [(), (0,), (0,), (1,), (1,2), (2,)]
DATA_SEED=51704
BUDGET=255
DEADLINE=58

@dataclass(frozen=True)
class Feature:
    id: int
    module: str
    name: str
    cost: int
    days: int
    value: int
    deps: tuple[int,...] # zero-based

def generate(seed=DATA_SEED):
    rng=random.Random(seed)
    features=[]
    for module,names in MODULES:
        start=len(features)
        for j,name in enumerate(names):
            c=rng.randint(6,25); t=rng.randint(1,5); v=rng.randint(12,75)
            features.append(Feature(start+j+1,module,name,c,t,v,tuple(start+d for d in LOCAL_DEPS[j])))
    return features

def write_instance(path, seed=DATA_SEED):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    with (path/'features.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['id','module','name','cost_10k_rub','days','value','requires'])
        for a in generate(seed):
            w.writerow([f'F{a.id:02}',a.module,a.name,a.cost,a.days,a.value,';'.join(f'F{j+1:02}' for j in a.deps)])
    (path/'instance.json').write_text(json.dumps({'seed':seed,'budget':BUDGET,'deadline':DEADLINE,'cost_unit':'10000 RUB','time_unit':'workdays, serial team','value_unit':'synthetic benefit points'},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def load_instance(path):
    path=Path(path); meta=json.loads((path/'instance.json').read_text(encoding='utf-8'))
    with (path/'features.csv').open(encoding='utf-8',newline='') as f:
        feats=[Feature(int(a['id'][1:]),a['module'],a['name'],int(a['cost_10k_rub']),int(a['days']),int(a['value']),tuple(int(j[1:])-1 for j in a['requires'].split(';') if j)) for a in csv.DictReader(f)]
    return Problem(feats,meta['budget'],meta['deadline'])

def bits(mask):
    while mask:
        b=mask & -mask; yield b.bit_length()-1; mask ^= b

class Problem:
    def __init__(self,features,budget,deadline):
        self.features=tuple(features); self.n=len(features); self.budget=budget; self.deadline=deadline
        if not features or budget<=0 or deadline<=0: raise ValueError('invalid instance')
        self.full=(1<<self.n)-1
        self.total_value=sum(f.value for f in features)
        self.closure=[]; self.deps=[]
        for i,f in enumerate(features):
            if f.id!=i+1 or min(f.cost,f.days,f.value)<=0 or any(d<0 or d>=i for d in f.deps):
                raise ValueError('IDs must be sequential, positive weights, topologically sorted dependencies')
            req=sum(1<<d for d in set(f.deps)); self.deps.append(req)
            m=1<<i
            for d in f.deps: m |= self.closure[d]
            self.closure.append(m)
        # Tables speed up raw evaluation without changing the model.
        self.blocks=[]
        for start in range(0,self.n,6):
            size=min(6,self.n-start); table=[]
            for m in range(1<<size):
                fs=[features[start+j] for j in bits(m)]
                table.append((sum(f.cost for f in fs),sum(f.days for f in fs),sum(f.value for f in fs)))
            self.blocks.append((start,(1<<size)-1,table))
        def density(i):
            c,t,v=self.totals(self.closure[i]); return v/(c/budget+t/deadline)
        self.priority=sorted(range(self.n),key=lambda i:(-density(i),i))
    def totals(self,mask):
        c=t=v=0
        for shift,lim,table in self.blocks:
            a,b,d=table[(mask>>shift)&lim]; c+=a; t+=b; v+=d
        return c,t,v
    def missing(self,mask):
        return sum((self.deps[i] & ~mask).bit_count() for i in bits(mask))
    def evaluate(self,mask):
        c,t,v=self.totals(mask); miss=self.missing(mask)
        violation=max(0,c-self.budget)+max(0,t-self.deadline)+miss
        return v-(self.total_value+1)*violation, violation==0, c,t,v,miss
    def repair(self,mask):
        """Accept requested bundles in fixed density order, adding prerequisites atomically."""
        out=0; c=t=0
        for i in self.priority:
            if not (mask>>i)&1 or (out>>i)&1: continue
            delta=self.closure[i]&~out
            dc,dt,_=self.totals(delta)
            if c+dc<=self.budget and t+dt<=self.deadline:
                out|=delta; c+=dc; t+=dt
        return out
    def decode(self,mask):
        return [self.features[i] for i in bits(mask)]
    def bitstring(self,mask):
        return ''.join('1' if (mask>>i)&1 else '0' for i in range(self.n))
