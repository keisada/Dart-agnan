import math

# Standard dartboard sectors in clockwise order starting from North (12 o'clock / Sector 20)
SECTOR_ORDER = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]

# Default calibrated ring radii for a 512x512 image centered at (256, 256)
# Standard board proportions relative to Double Ring Outer Radius (~170 mm):
# Double Bull: ~6.35 mm  (ratio: 0.037)
# Outer Bull:  ~15.9 mm  (ratio: 0.093)
# Triple In:   ~97.0 mm  (ratio: 0.570)
# Triple Out:  ~107.0 mm (ratio: 0.630)
# Double In:   ~162.0 mm (ratio: 0.953)
# Double Out:  ~170.0 mm (ratio: 1.000)

class DartScoreCalculator:
    def __init__(self, center=(256, 256), r_double_out=220.0):
        self.cx, self.cy = center
        self.r_double_out = float(r_double_out)

        # Compute ring boundaries based on physical dartboard ratios
        self.r_double_bull = self.r_double_out * (6.35 / 170.0)
        self.r_single_bull = self.r_double_out * (15.9 / 170.0)
        self.r_triple_in   = self.r_double_out * (97.0 / 170.0)
        self.r_triple_out  = self.r_double_out * (107.0 / 170.0)
        self.r_double_in   = self.r_double_out * (162.0 / 170.0)

    def calculate_score(self, x, y):
        """
        Takes (x, y) coordinates of a dart tip and returns a score breakdown dictionary.
        """
        dx = x - self.cx
        dy = self.cy - y  # Invert Y so North is positive Y
        r = math.sqrt(dx ** 2 + dy ** 2)

        # 1. Bullseye checks
        if r <= self.r_double_bull:
            return {"sector": "BULL", "multiplier": 2, "points": 50, "description": "Double Bull (50)"}
        if r <= self.r_single_bull:
            return {"sector": "BULL", "multiplier": 1, "points": 25, "description": "Single Bull (25)"}

        # 2. Outside the scoring board (Miss / Pudlo)
        if r > self.r_double_out:
            return {"sector": 0, "multiplier": 0, "points": 0, "description": "Miss (0)"}

        # 3. Determine base sector (1-20) from angle
        # math.atan2(dx, dy) returns angle in radians clockwise from North (12 o'clock)
        angle_rad = math.atan2(dx, dy)
        angle_deg = math.degrees(angle_rad)
        if angle_deg < 0:
            angle_deg += 360.0

        # Each sector spans 18 degrees, centered around sector lines (shift by 9 deg)
        sector_idx = int((angle_deg + 9.0) // 18) % 20
        sector_val = SECTOR_ORDER[sector_idx]

        # 4. Determine multiplier (Single, Double, Triple)
        if self.r_triple_in <= r <= self.r_triple_out:
            return {
                "sector": sector_val,
                "multiplier": 3,
                "points": sector_val * 3,
                "description": f"Triple {sector_val} ({sector_val * 3})"
            }
        elif self.r_double_in <= r <= self.r_double_out:
            return {
                "sector": sector_val,
                "multiplier": 2,
                "points": sector_val * 2,
                "description": f"Double {sector_val} ({sector_val * 2})"
            }
        else:
            return {
                "sector": sector_val,
                "multiplier": 1,
                "points": sector_val,
                "description": f"Single {sector_val} ({sector_val})"
            }

    def score_turn(self, dart_points):
        """
        Takes list of (x, y) tuples for all darts in a turn and returns summary.
        """
        results = [self.calculate_score(x, y) for (x, y) in dart_points]
        total_points = sum(r["points"] for r in results)
        return {
            "darts": results,
            "total_points": total_points
        }

if __name__ == "__main__":
    calc = DartScoreCalculator(center=(256, 256), r_double_out=220)
    print("Testy kalkulatora punktow (dla tarczy 512x512):")
    test_cases = [
        (256, 256),   # Srodek (Double Bull)
        (256, 150),   # Potrojna 20 (gora)
        (256, 40),    # Podwojna 20 (sam szczyt)
        (450, 450),   # Poza tarcza (Pudlo)
    ]
    for x, y in test_cases:
        res = calc.calculate_score(x, y)
        print(f" Punkt ({x}, {y}) -> {res['description']}")
