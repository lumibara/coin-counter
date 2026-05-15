import unittest
from src.coin_counter import CoinCounter


class TestCoinCounterUnit(unittest.TestCase):
    def test_run_returns_none(self):
        counter = CoinCounter()
        result = counter.run()
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
