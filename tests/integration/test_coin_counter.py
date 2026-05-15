import unittest
from src.coin_counter import CoinCounter


class TestCoinCounterIntegration(unittest.TestCase):
    def test_run_completes_without_error(self):
        counter = CoinCounter()
        counter.run()


if __name__ == "__main__":
    unittest.main()
