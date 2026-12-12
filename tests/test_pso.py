"""
Teste automate pentru algoritmul PSO (src/pso.py).

Rulare (din folderul proiectului):
    python -m unittest discover -s tests -v

Pentru testele de convergenta folosim o functie simpla, cu maximul cunoscut:
    f(x, y) = -((x - 3)^2 + (y + 2)^2)   -> maxim 0 in punctul (3, -2)
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pso import (PSO, Parametri, Particula, Problema, copie, creeaza_particula,
                 initializare,
                 limiteaza)


def functie_test(pozitie):
    x, y = pozitie
    return -((x - 3) ** 2 + (y + 2) ** 2)


def problema_test():
    return Problema(functie_test, -10, 10, -10, 10)


class TestLimiteaza(unittest.TestCase):
    """limiteaza(valoare, minim, maxim) trebuie sa intoarca o valoare din [minim, maxim]."""

    def test_valoare_in_interval_ramane_neschimbata(self):
        self.assertEqual(limiteaza(5, 0, 10), 5)

    def test_valoare_sub_minim_devine_minim(self):
        self.assertEqual(limiteaza(-3, 0, 10), 0)

    def test_valoare_peste_maxim_devine_maxim(self):
        self.assertEqual(limiteaza(15, 0, 10), 10)

    def test_valori_egale_cu_capetele(self):
        self.assertEqual(limiteaza(0, 0, 10), 0)
        self.assertEqual(limiteaza(10, 0, 10), 10)


class TestCopie(unittest.TestCase):

    def test_copie_are_aceleasi_valori(self):
        p = Particula()
        p.x, p.y, p.fitness = 1.5, -2.5, 7.0
        c = copie(p)
        self.assertEqual((c.x, c.y, c.fitness), (1.5, -2.5, 7.0))

    def test_copie_este_obiect_independent(self):
        p = Particula()
        p.x = 1.0
        c = copie(p)
        p.x = 99.0                      # modificam originalul
        self.assertEqual(c.x, 1.0)      # copia nu se schimba


class TestCreeazaParticula(unittest.TestCase):

    def test_particula_noua_este_in_domeniu_si_are_optim_personal(self):
        for _ in range(50):
            p = creeaza_particula(problema_test())
            self.assertTrue(-10 <= p.x <= 10 and -10 <= p.y <= 10)
            self.assertAlmostEqual(p.fitness, functie_test([p.x, p.y]))
            self.assertEqual((p.optim_personal.x, p.optim_personal.y,
                              p.optim_personal.fitness), (p.x, p.y, p.fitness))

    def test_optim_personal_este_copie_nu_aceeasi_particula(self):
        p = creeaza_particula(problema_test())
        self.assertIsNot(p.optim_personal, p)


class TestInitializare(unittest.TestCase):

    def test_zero_particule_da_roi_gol(self):
        self.assertEqual(initializare(problema_test(), Parametri(numar_particule=0)), [])


    def setUp(self):
        self.problema = problema_test()
        self.parametri = Parametri(numar_particule=30)
        self.roi = initializare(self.problema, self.parametri)

    def test_numar_corect_de_particule(self):
        self.assertEqual(len(self.roi), 30)

    def test_particulele_sunt_in_domeniu(self):
        for p in self.roi:
            self.assertTrue(-10 <= p.x <= 10)
            self.assertTrue(-10 <= p.y <= 10)

    def test_fitness_calculat_si_optim_personal_egal_cu_pozitia(self):
        for p in self.roi:
            self.assertAlmostEqual(p.fitness, functie_test([p.x, p.y]))
            self.assertEqual((p.optim_personal.x, p.optim_personal.y), (p.x, p.y))


class TestVecinatati(unittest.TestCase):

    def setUp(self):
        self.pso = PSO(problema_test(), Parametri(numar_particule=10),
                       varianta="lbest_social", marime_vecinatate=3, seed=1)

    def test_vecini_sociali_la_mijloc(self):
        self.assertEqual(self.pso.vecini_sociali(5), [4, 5, 6])

    def test_vecini_sociali_circular_la_capete(self):
        # roiul este privit ca un inel: dupa ultima particula urmeaza prima
        self.assertEqual(self.pso.vecini_sociali(0), [9, 0, 1])
        self.assertEqual(self.pso.vecini_sociali(9), [8, 9, 0])

    def test_vecini_geografici_contin_particula_insasi(self):
        vecini = self.pso.vecini_geografici(4)
        self.assertEqual(len(vecini), 3)
        self.assertEqual(vecini[0], 4)  # distanta pana la ea insasi este 0

    def test_varianta_necunoscuta_da_eroare(self):
        self.pso.varianta = "ceva_gresit"
        with self.assertRaises(ValueError):
            self.pso.optim_social_pentru(0)

    def test_gbest_foloseste_optimul_global(self):
        self.pso.varianta = "gbest"
        self.assertIs(self.pso.optim_social_pentru(3), self.pso.optim_social)


class TestIteratie(unittest.TestCase):
    """Proprietati care trebuie sa ramana adevarate dupa fiecare iteratie."""

    def setUp(self):
        self.pso = PSO(problema_test(), Parametri(numar_particule=15), seed=7)

    def test_pozitiile_raman_in_domeniu(self):
        for _ in range(20):
            self.pso.iteratie()
            for p in self.pso.roi:
                self.assertTrue(-10 <= p.x <= 10 and -10 <= p.y <= 10)

    def test_viteza_nu_depaseste_vmax(self):
        for _ in range(20):
            self.pso.iteratie()
            for p in self.pso.roi:
                self.assertLessEqual(abs(p.vx), self.pso.vmax_x + 1e-12)
                self.assertLessEqual(abs(p.vy), self.pso.vmax_y + 1e-12)

    def test_cel_mai_bun_fitness_nu_scade_niciodata(self):
        for _ in range(20):
            self.pso.iteratie()
        istoric = self.pso.istoric_fitness
        self.assertEqual(len(istoric), 21)  # valoarea initiala + 20 de iteratii
        for anterior, urmator in zip(istoric, istoric[1:]):
            self.assertGreaterEqual(urmator, anterior)

    def test_optim_social_este_cel_mai_bun_dintre_optimele_personale(self):
        for _ in range(10):
            self.pso.iteratie()
        for p in self.pso.roi:
            self.assertGreaterEqual(self.pso.optim_social.fitness,
                                    p.optim_personal.fitness)


class TestOptimizare(unittest.TestCase):
    """PSO trebuie sa gaseasca maximul cunoscut (3, -2) al functiei de test."""

    def verifica_varianta(self, varianta):
        pso = PSO(problema_test(), Parametri(numar_particule=20, numar_iteratii=100),
                  varianta=varianta, seed=42)
        rezultat = pso.optimizare()
        self.assertAlmostEqual(rezultat.x, 3, delta=0.1)
        self.assertAlmostEqual(rezultat.y, -2, delta=0.1)
        self.assertEqual(pso.iteratie_curenta, 100)  # s-a oprit dupa numar_iteratii pasi

    def test_gbest(self):
        self.verifica_varianta("gbest")

    def test_lbest_social(self):
        self.verifica_varianta("lbest_social")

    def test_lbest_geografic(self):
        self.verifica_varianta("lbest_geografic")

    def test_acelasi_seed_da_acelasi_rezultat(self):
        r1 = PSO(problema_test(), Parametri(numar_iteratii=30), seed=5).optimizare()
        r2 = PSO(problema_test(), Parametri(numar_iteratii=30), seed=5).optimizare()
        self.assertEqual((r1.x, r1.y, r1.fitness), (r2.x, r2.y, r2.fitness))


if __name__ == "__main__":
    unittest.main()
