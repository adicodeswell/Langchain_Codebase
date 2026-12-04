from langchain_core.tools import tool


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


result = multiply.invoke({"a": 3, "b": 5})

print("Result:", result)
print("Name:", multiply.name)
print("Description:", multiply.description)
print("Args schema:", multiply.args)
