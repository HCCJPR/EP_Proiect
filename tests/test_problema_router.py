"""
Teste automate pentru modelul problemei (src/problema_router.py)
si un test de integrare PSO + problema routerului.

Rulare (din folderul proiectului):
    python -m unittest discover -s tests -v
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import problema_router as pr
from pso import PSO, Parametri, Problema


def semnal_fara_pereti(distanta):
    """Formula log-distance path loss, fara pereti (calculata de mana)."""
    return pr.P_TX - (pr.PL0 + 10 * pr.N_EXPONENT * math.log10(distanta))


class TestIntersectiePerete(unittest.TestCase):
    """Perete vertical de la (5, 0) la (5, 10)."""

    A, B = (5.0, 0.0), (5.0, 10.0)

    def test_segment_care_traverseaza_peretele(self):
        puncte = np.array([[8.0, 5.0]])
        rezultat = pr._intersecteaza_perete((2.0, 5.0), puncte, self.A, self.B)
        self.assertTrue(rezultat[0])

    def test_segment_de_aceeasi_parte_a_peretelui(self):
        puncte = np.array([[4.0, 5.0]])
        rezultat = pr._intersecteaza_perete((2.0, 5.0), puncte, self.A, self.B)
        self.assertFalse(rezultat[0])

    def test_segment_care_trece_pe_langa_perete(self):
        # linia trece pe la y = 12, deasupra capatului peretelui
        puncte = np.array([[8.0, 12.0]])
        rezultat = pr._intersecteaza_perete((2.0, 12.0), puncte, self.A, self.B)
        self.assertFalse(rezultat[0])


class TestCalculeazaSemnal(unittest.TestCase):

    def test_semnal_fara_perete_respecta_formula(self):
        # routerul si punctul sunt in living, fara pereti intre ei
        semnal = pr.calculeaza_semnal([10.0, 8.0], np.array([[12.0, 8.0]]))
        self.assertAlmostEqual(semnal[0], semnal_fara_pereti(2.0))

    def test_peretele_de_beton_scade_semnalul_cu_atenuarea_lui(self):
        # din living (10, 8) in dormitorul 1 (6, 8): se traverseaza peretele de beton x = 7
        semnal = pr.calculeaza_semnal([10.0, 8.0], np.array([[6.0, 8.0]]))
        self.assertAlmostEqual(semnal[0], semnal_fara_pereti(4.0) - pr.BETON)

    def test_semnalul_scade_cu_distanta(self):
        puncte = np.array([[11.0, 8.0], [12.0, 8.0], [13.0, 8.0]])
        semnal = pr.calculeaza_semnal([10.0, 8.0], puncte)
        self.assertGreater(semnal[0], semnal[1])
        self.assertGreater(semnal[1], semnal[2])

    def test_distanta_foarte_mica_nu_da_eroare(self):
        # in pozitia routerului distanta e 0; codul o limiteaza la 0.5 m
        semnal = pr.calculeaza_semnal([10.0, 8.0], np.array([[10.0, 8.0]]))
        self.assertAlmostEqual(semnal[0], semnal_fara_pereti(0.5))

    def test_un_semnal_pentru_fiecare_punct_din_grila(self):
        semnal = pr.calculeaza_semnal([10.0, 6.0])
        self.assertEqual(len(semnal), len(pr.PUNCTE))


class TestFunctiiFitness(unittest.TestCase):

    def test_acoperirea_este_procent_intre_0_si_100(self):
        for pozitie in ([1, 1], [10, 6], [19, 11]):
            valoare = pr.fitness_acoperire(pozitie)
            self.assertTrue(0 <= valoare <= 100)

    def test_router_in_centru_acopera_mai_mult_decat_in_colt(self):
        self.assertGreater(pr.fitness_acoperire([10, 6]), pr.fitness_acoperire([0.5, 0.5]))

    def test_semnal_minim_este_minimul_hartii(self):
        pozitie = [10, 6]
        self.assertAlmostEqual(pr.fitness_semnal_minim(pozitie),
                               pr.calculeaza_semnal(pozitie).min())


class TestIntegrarePSORouter(unittest.TestCase):
    """PSO rulat pe problema reala a routerului."""

    def test_pso_gaseste_o_pozitie_valida_si_mai_buna_decat_la_start(self):
        problema = Problema(pr.fitness_acoperire, 0, pr.LATIME, 0, pr.INALTIME)
        pso = PSO(problema, Parametri(numar_particule=10, numar_iteratii=15), seed=3)
        fitness_initial = pso.optim_social.fitness
        rezultat = pso.optimizare()

        self.assertTrue(0 <= rezultat.x <= pr.LATIME)
        self.assertTrue(0 <= rezultat.y <= pr.INALTIME)
        self.assertGreaterEqual(rezultat.fitness, fitness_initial)
        self.assertGreater(rezultat.fitness, 50)  # o pozitie buna acopera peste jumatate


if __name__ == "__main__":
    unittest.main()
