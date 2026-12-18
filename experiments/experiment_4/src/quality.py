"""Small real-code regression probes, deliberately not a replacement for coding benchmarks."""
import ast
import hashlib
import json

PROBES = [
    {"id": "add", "prompt": 'def add(a, b):\n    """Return the sum of a and b."""\n    return ', "expected": "a + b"},
    {"id": "square", "prompt": 'def square(x):\n    """Return x squared."""\n    return ', "expected": "x * x"},
    {"id": "empty", "prompt": 'def is_empty(items):\n    """Return whether the list has no elements."""\n    return ', "expected": "len(items) == 0"},
    {"id": "first", "prompt": 'def first(items):\n    """Return the first item of a nonempty list."""\n    return ', "expected": "items[0]"},
]


async def quality_probe(backend):
    results = []
    for probe in PROBES:
        response = await backend.client.post("/v1/completions", json={
            "model": backend.model, "prompt": probe["prompt"], "max_tokens": 32,
            "temperature": 0, "seed": 42, "stop": ["\n"],
        }, timeout=30)
        response.raise_for_status()
        completion = response.json()["choices"][0]["text"].strip()
        try:
            generated = ast.dump(ast.parse(completion, mode="eval"), include_attributes=False)
            expected = ast.dump(ast.parse(probe["expected"], mode="eval"), include_attributes=False)
            exact, valid = generated == expected, True
        except SyntaxError:
            exact, valid = False, False
        results.append({"id": probe["id"], "completion": completion, "expression_match": exact, "syntax_valid": valid})
    return {"probe_sha256": hashlib.sha256(json.dumps(PROBES, sort_keys=True).encode()).hexdigest(),
            "expression_match_rate": sum(r["expression_match"] for r in results) / len(results),
            "results": results, "scope": "four expression-completion checks; no functional benchmark claim"}
