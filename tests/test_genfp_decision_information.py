"""Arithmetic witnesses for the GenFP decision-information note, not model evaluations."""
import math
import unittest
from fractions import Fraction as F
from itertools import product


def heat(x):
    temps = tuple(q / v for q, v in zip((1, 1, 2), x, strict=True))
    return temps, temps[0] + temps[1] + 2 * temps[2]


def margin(x, c, first):
    limits = (1 / c, 2, 3) if first else (2, 1 / c, 3)
    return tuple(b - t for b, t in zip(limits, heat(x)[0], strict=True))


def rates(p, q):
    return math.log2(1 + p / (1 + 2*q)), math.log2(1 + q / (1 + 2*p))


def wireless_gradient(p, q):
    s, t = (1 + p + 2*q), (1 + q + 2*p)
    c = math.log(2)
    return ((1/(s*c), -2*p/((1+2*q)*s*c)), (-2*q/((1+2*p)*t*c), 1/(t*c)))


def matvec(matrix, v):
    return tuple(sum(a*b for a, b in zip(row, v, strict=True)) for row in matrix)


class DecisionInformation(unittest.TestCase):
    def test_known_deficit_hidden_resource_effect(self):
        a = ((F(3,4), F(1,4)), (F(1,4), F(3,4)))
        b = a[::-1]
        start = (F(1,2),)*2
        target = (F(3,5), F(3,10))
        self.assertEqual(matvec(a,start), matvec(b,start))
        for rows in ((a,b), (tuple(zip(*a)),tuple(zip(*b)))):
            self.assertEqual([sorted(row) for row in rows[0]], [sorted(row) for row in rows[1]])
        feasible = []
        for k in (a,b):
            feasible.append({i for i in range(101)
                             if all(value>=limit for value,limit in
                                    zip(matvec(k,(F(i,100),1-F(i,100))),target))})
        self.assertEqual(feasible,[set(range(70,91)),set(range(10,31))])
        self.assertFalse(feasible[0] & feasible[1])
        d = (F(1,5),F(-1,5))
        self.assertEqual([matvec(k,d)[0] for k in (a,b)],[F(1,10),F(-1,10)])

    def test_same_multiset_different_feasible_action(self):
        start = (F(1),)*3
        self.assertEqual(sorted(margin(start, F(1), True)), sorted(margin(start, F(1), False)))
        optimal = (F(1), F(2, 3), F(4, 3))
        self.assertEqual(heat(optimal)[1], F(11, 2))
        self.assertEqual(min(margin(optimal, F(1), True)), 0)
        self.assertLess(min(margin(optimal, F(1), False)), 0)
        # Identical current and change multisets do not give identical post-action minima.
        now = (5, 30)
        changes = (-10, 0)
        self.assertEqual([min(a+b for a,b in zip(now,d)) for d in (changes,changes[::-1])], [-5,5])

    def test_full_allocation_grid_and_near_symmetry(self):
        # Denominator 60 contains the analytic optima for every case below.
        designs = [(F(i,60), F(j,60), F(180-i-j,60))
                   for i in range(30,111) for j in range(30,141-i)]
        for c in (F(3,4), F(4,5), F(9,10), F(1)):
            feasible = [x for x in designs if x[0]>=c]
            optimum = min(heat(x)[1] for x in feasible)
            common = min(heat(x)[1] for x in feasible if x[1]>=c)
            self.assertEqual(optimum, 1/c + 9/(3-c))
            self.assertEqual(common, 2/c + 4/(3-2*c))
            self.assertEqual(common-optimum, (4*c-3)**2/(c*(3-2*c)*(3-c)))
            if c==F(9,10):
                self.assertEqual(common-optimum,F(10,63))
        for d in (F(0),F(1,10),F(1,4),F(1,3)):
            value = min(heat(x)[1] for x in designs if x[0]>=1 and abs(x[0]-x[1])<=d)
            self.assertEqual(value-F(11,2), (1-3*d)**2/(2*(1-d*d)))

    def test_paid_asymmetric_probe_distinguishes(self):
        probe = (F(11,10), F(1), F(9,10))
        self.assertEqual(sum(probe), 3)
        self.assertGreater(heat(probe)[1], 6)
        self.assertEqual([min(margin(probe,F(1),side)) for side in (True,False)], [F(1,11),0])
        for a in (F(1),F(11,10),F(4,3)):
            x = (a,a,3-2*a)
            self.assertEqual(sorted(margin(x,F(1),True)),sorted(margin(x,F(1),False)))
            self.assertGreaterEqual(heat(x)[1],6)

    def test_wireless_optima_and_controls(self):
        low, high = .04, .4
        q = 3*math.expm1(low*math.log(2))
        equal = sum(rates(1,1))
        best = sum(rates(1,q))
        self.assertAlmostEqual(best, .9319355516927432)
        self.assertAlmostEqual(best-equal, .1018605531350557)
        self.assertAlmostEqual(sum(rates(1,1/3)),equal)
        self.assertGreater(sum(rates(1,.1)),equal)
        self.assertLess(sum(rates(1,.1)),best)
        # All four labelings, not just the pair that needs different decisions.
        axis = [i/100 for i in range(101)]+[q,3*(2**high-1)]
        grid = [(p,r,rates(p,r)) for p,r in product(axis, repeat=2)]
        for a,b in product((low,high),repeat=2):
            admissible = [(p,r,sum(s)) for p,r,s in grid if s[0]>=a-1.e-12 and s[1]>=b-1.e-12]
            self.assertAlmostEqual(max(v for p,r,v in admissible if p==r),equal)
            self.assertAlmostEqual(max(v for _,_,v in admissible),equal if a==b==high else best)
            if a!=b:
                self.assertAlmostEqual(max(v for p,r,v in admissible
                                           if min(rates(p,r))>=high-1.e-12),equal)

    def test_response_pairing_and_derivative(self):
        p,q = .54,.77
        d,w = (.09,-.12),(.9,.1)
        k = wireless_gradient(p,q)
        eps = 1.e-5
        plus,minus = [rates(p+e*d[0],q+e*d[1]) for e in (eps,-eps)]
        delta = matvec(k,d)
        for a,b,t in zip(plus,minus,delta):
            self.assertAlmostEqual((a-b)/(2*eps),t,places=9)
        pull = matvec(tuple(zip(*k)),w)
        self.assertAlmostEqual(sum(a*b for a,b in zip(w,delta)),sum(a*b for a,b in zip(pull,d)))
        perm = wireless_gradient(q,p)
        self.assertEqual(matvec(perm,d[::-1]),delta[::-1])
        self.assertEqual(matvec(tuple(zip(*perm)),w[::-1]),pull[::-1])
        self.assertNotEqual(matvec(tuple(zip(*k)),w[::-1]),pull)


if __name__=="__main__":
    unittest.main()
