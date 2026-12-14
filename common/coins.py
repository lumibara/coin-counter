"""
Euro coin denominations and their properties.
"""

# Denominations. Index = class id
DENOMINATIONS = [
    "1cent",
    "2cent",
    "5cent",
    "10cent",
    "20cent",
    "50cent",
    "1euro",
    "2euro",
]

# Value of each denomination, in cents
CENTS = {
    "1cent": 1,
    "2cent": 2,
    "5cent": 5,
    "10cent": 10,
    "20cent": 20,
    "50cent": 50,
    "1euro": 100,
    "2euro": 200,
}

# Bimetallic coins: the inner metal and the rim differ in colour
BIMETALLIC = {"1euro", "2euro"}


def total_cents(names: list[str | None]) -> int:
    """
    Sum of the denominations, in cents. An unclassified coin (None) counts as 0.
    """
    return sum(CENTS[name] for name in names if name is not None)
