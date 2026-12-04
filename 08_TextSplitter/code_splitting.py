from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text = '''
import math


class Calculator:
    """A simple calculator for mathematical operations."""

    def add(self, a, b):
        return a + b

    def subtract(self, a, b):
        return a - b

    def multiply(self, a, b):
        return a * b

    def divide(self, a, b):
        if b == 0:
            raise ValueError("Cannot divide by zero")
        return a / b


class ScientificCalculator(Calculator):
    """Extends Calculator with scientific operations."""

    def square_root(self, number):
        if number < 0:
            raise ValueError("Number must be non-negative")
        return math.sqrt(number)

    def power(self, base, exponent):
        return base ** exponent

    def factorial(self, number):
        return math.factorial(number)


def is_prime(number):
    """Check whether a number is prime."""
    if number < 2:
        return False

    for i in range(2, int(math.sqrt(number)) + 1):
        if number % i == 0:
            return False

    return True


def fibonacci(n):
    """Generate the first n Fibonacci numbers."""
    sequence = []
    a, b = 0, 1

    for _ in range(n):
        sequence.append(a)
        a, b = b, a + b

    return sequence


def main():
    calculator = ScientificCalculator()

    print(calculator.add(10, 20))
    print(calculator.square_root(144))
    print(calculator.factorial(5))
    print(is_prime(17))
    print(fibonacci(10))


if __name__ == "__main__":
    main()
'''
splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=100,
    chunk_overlap=10
)

result = splitter.split_text(text)

print(result[0])