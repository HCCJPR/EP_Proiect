
import math
from numpy import random


class Particula:
    def __init__(self):
        self.x = 0.0             
        self.y = 0.0
        self.vx = 0.0              
        self.vy = 0.0
        self.fitness = -math.inf
        self.optim_personal = None















"""
Precondiții:
- parametri.numar_particule este un număr întreg pozitiv
- problema.x_min și problema.x_max sunt numere reale, cu problema.x_min <= problema.x_max
- problema.y_min și problema.y_max sunt numere reale, cu problema.y_min <= problema.y_max

- problema.functie_obiectiv este o funcție 
care primește o listă de două elemente și returnează un număr real

Postcondiții:
- Returnează o listă de obiecte de tip Particula, fiecare având atributele x, y, 
    fitness și optim_personal inițializat corespunzător

Invariant:
(I) : roi
"""



def initializare(problema, parametri):
    # {P0}
    roi = [] # A1
    # {P1}
    k = 0 # A2
    # {P2}
    if parametri.numar_particule <= 0: # c1
        # {P3}
        return []
    
    # {P4}
    if problema.x_min > problema.x_max: # c2
        # {P5}
        return []
    # {P6}
    if problema.y_min > problema.y_max: # c3
        # {P7}
        return []
    
    # {I}
    while k < parametri.numar_particule: # c4
        p = Particula()
        p.x = random.uniform(problema.x_min, problema.x_max)
        p.y = random.uniform(problema.y_min, problema.y_max)
        p.fitness = problema.functie_obiectiv([p.x, p.y])
        pnou = Particula()  
        pnou.x = p.x
        pnou.y = p.y
        pnou.fitness = p.fitness
        p.optim_personal = pnou
        roi.append(p)
        k += 1
    # {P8}
    return roi


"""
DEMONSTRAȚIE FORMALĂ:

P -> {P0} (sunt citiți parametrii de intrare)
{P0} - A1 > {P1} (se inițializează lista de particule)
{P1} - A2 > {P2} (se inițializează contorul k)
{P2 și c1}-> {P3} (numărul de particule este invalid, ieșim din program)
{P2 și non c1} -> {P4} (se verifică limitele variabilelor)
{P4 și c2} -> {P5} (limita inferioară a variabilei x este mai mare decât cea superioară)
{P4 și non c2} -> {P6} (se verifică limita variabilei y)
{P6 și c3} -> {P7} (limita inferioară a variabilei y este mai mare decât cea superioară)
{P6 și non c3} -> {I} (se intră în bucla de inițializare a particule)
{I și c4} -> {I} (se generează o particulă aleatoare, se calculează fitness-ul și se adaugă în lista de particule)
{I și non c4} -> {P8} (s-au generat toate particulele, se returnează lista de particule)
{P8} -> {Q} (s-a trece în postcondiții)
P -> Q


DEMONSTRAȚIE INVARIANT (inducție matematică):

Presupunem că P(k) reprezintă faptul că roi conține k particule corecte.
Demonstrăm că P(k+1) este adevărată: roi conține k+1 particule corecte.

Pas 0: înainte de buclă roi = [], deci P(0) este adevărată (nu avem nicio particulă).

Pas k+1: se creează particula p:
    - p.x = random.uniform(x_min, x_max), deci x_min <= p.x <= x_max
    - p.y = random.uniform(y_min, y_max), deci y_min <= p.y <= y_max
    - p.fitness = functie_obiectiv([p.x, p.y])
    - pnou are aceleași x, y, fitness ca p, deci p.optim_personal este corect
Deci p este corectă. La lista roi, pe care am presupus-o adevărată în P(k),
adăugăm p. Deci vom avea k+1 particule corecte în roi.

Deci P(k) implică P(k+1) => P(n) adevărată oricare ar fi n >= 1,
adică la final roi conține n = numar_particule particule corecte.


FINITUDINE:

T(k) = n - k - 1, strict descrescătoare deoarece k crește constant (k += 1)
T(k+1) - T(k) = (n - (k+1) - 1) - (n - k - 1) = n - k - 1 - 1 - n + k + 1 = -1 < 0
=> T(k+1) < T(k), adică la pasul următor valoarea scade, deci funcția este descrescătoare.
Cum k < n, k poate fi maxim n-1, deci T(n-1) = n - (n-1) - 1 = 0,
deci funcția ajunge la 0, adică este descrescătoare și finită.
Bucla se execută de exact n ori.
"""
