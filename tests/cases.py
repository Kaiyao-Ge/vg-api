"""Turn tables into tests, and mark the tests that must run alone."""
from functools import wraps
import re


class each:
    """Make one test of every entry of a table. The test receives the name and the values of its entry. The table can
    also be a list of names."""
    def __init__(self, table):
        self.table = table if isinstance(table, dict) else dict.fromkeys(table, ())

    def __call__(self, test):
        self.test = test
        return self

    def __set_name__(self, owner, name):
        delattr(owner, name)
        for entry, values in self.table.items():
            title = re.sub(r"[\s.]+", "_", f"{name} {entry}")  # unittest splits names at dots.
            if hasattr(owner, title):
                raise ValueError(f"Two tests are called {title}")
            setattr(owner, title, self.bind(entry, values))

    def bind(self, entry, values):
        return wraps(self.test)(lambda case: self.test(case, entry, *values))


def alone(test):
    """Run this test after all others, without other tests in parallel. It needs most of the GPU or the memory."""
    test.alone = True
    return test
