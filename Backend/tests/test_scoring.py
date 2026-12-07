import math
from unittest import TestCase

from app.services.vision.scoring import calculate_score, score_hit, standard_radii


class ScoreHitTest(TestCase):
    center = (500, 500)
    radii = standard_radii(170)

    def test_all_twenty_sectors_and_ring_multipliers(self):
        order = (20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5)
        for index, sector in enumerate(order):
            angle = math.radians(index * 18)
            for distance, multiplier, prefix in ((72, 1, "S"), (135, 1, "S"), (102, 3, "T"), (166, 2, "D")):
                with self.subTest(sector=sector, distance=distance):
                    x = self.center[0] + distance * math.sin(angle)
                    y = self.center[1] - distance * math.cos(angle)
                    hit = score_hit(x, y, self.center, self.radii)
                    self.assertEqual(hit, (f"{prefix}{sector}", sector, multiplier, sector * multiplier))
                    self.assertEqual(calculate_score(x, y, self.center, self.radii), (hit.field, hit.score))

    def test_bulls_and_miss(self):
        cases = (
            (0, ("BULL", "BULL", 2, 50)),
            (10, ("OUTER BULL", "BULL", 1, 25)),
            (170, ("D20", 20, 2, 40)),
            (171, ("MISS", 0, 0, 0)),
        )
        for distance, expected in cases:
            with self.subTest(distance=distance):
                self.assertEqual(score_hit(500, 500 - distance, self.center, self.radii), expected)
