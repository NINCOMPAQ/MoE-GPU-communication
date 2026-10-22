import random
import unittest
from scheduling import birkhoff, topology, validate, traffic

class SchedulerTests(unittest.TestCase):
    def test_conservation_and_endpoint_constraints(self):
        rng = random.Random(17)
        for n in (3,4):
            mapping = list(range(n))
            model = {'pairs': {f'{i},{j}': {'alpha_us': rng.random()*20, 'us_per_byte': rng.random()*.001} for i in mapping for j in mapping if i != j}}
            cases = [[[0]*n for _ in range(n)]]
            for seed in range(100):
                cases.append([[rng.randrange(1000) if rng.random() < .6 else 0 for j in range(n)] for i in range(n)])
                for p in ('balanced','hotspot_16','zipf','sparse','random'):
                    cases.append(traffic(n, 10001, p, seed))
            for t in cases:
                validate(t,birkhoff(t))
                validate(t,topology(t,mapping,model))

if __name__ == '__main__':
    unittest.main()
