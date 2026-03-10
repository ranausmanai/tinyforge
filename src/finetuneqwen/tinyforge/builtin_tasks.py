"""Built-in coding tasks for zero-config self-improvement.

These are original tasks (not from HumanEval/MBPP) so there are no
contamination concerns. Each task has multiple test cases for reliable
verification.
"""

from finetuneqwen.tinyforge.task import Task

CODING_TASKS = [
    Task(
        id="fizzbuzz", task_type="code", entry_point="fizzbuzz",
        prompt="Write a function fizzbuzz(n) that returns 'Fizz' for multiples of 3, 'Buzz' for multiples of 5, 'FizzBuzz' for multiples of both, and the number as a string otherwise.",
        tests=[
            {"input": [1], "expected": "1"}, {"input": [3], "expected": "Fizz"},
            {"input": [5], "expected": "Buzz"}, {"input": [15], "expected": "FizzBuzz"},
            {"input": [7], "expected": "7"}, {"input": [30], "expected": "FizzBuzz"},
        ],
    ),
    Task(
        id="reverse_words", task_type="code", entry_point="reverse_words",
        prompt="Write a function reverse_words(s) that reverses the order of words in a string. Collapse multiple spaces into single spaces and strip leading/trailing spaces.",
        tests=[
            {"input": ["hello world"], "expected": "world hello"},
            {"input": ["  the sky is blue  "], "expected": "blue is sky the"},
            {"input": ["a"], "expected": "a"}, {"input": [""], "expected": ""},
        ],
    ),
    Task(
        id="flatten", task_type="code", entry_point="flatten",
        prompt="Write a function flatten(lst) that takes an arbitrarily nested list and returns a flat list of all values.",
        tests=[
            {"input": [[[1, [2, [3, 4], 5]]]], "expected": [1, 2, 3, 4, 5]},
            {"input": [[[1, 2, 3]]], "expected": [1, 2, 3]},
            {"input": [[[]]], "expected": []},
            {"input": [[[1, [2], [[3]]]]], "expected": [1, 2, 3]},
        ],
    ),
    Task(
        id="most_frequent", task_type="code", entry_point="most_frequent",
        prompt="Write a function most_frequent(lst) that returns the most frequently occurring element. If tied, return the one that appears first.",
        tests=[
            {"input": [[1, 2, 3, 2, 2, 1]], "expected": 2},
            {"input": [["a", "b", "a"]], "expected": "a"},
            {"input": [[5]], "expected": 5},
            {"input": [[1, 2, 3, 1, 2, 3, 1]], "expected": 1},
        ],
    ),
    Task(
        id="caesar_cipher", task_type="code", entry_point="caesar",
        prompt="Write a function caesar(text, shift) that applies a Caesar cipher. Only shift letters (a-z, A-Z), leave other characters unchanged. Wrap around (z+1=a).",
        tests=[
            {"input": ["abc", 1], "expected": "bcd"},
            {"input": ["xyz", 3], "expected": "abc"},
            {"input": ["Hello, World!", 13], "expected": "Uryyb, Jbeyq!"},
            {"input": ["abc", 0], "expected": "abc"},
            {"input": ["ABC", 26], "expected": "ABC"},
        ],
    ),
    Task(
        id="valid_parens", task_type="code", entry_point="is_valid",
        prompt="Write a function is_valid(s) that checks if a string of brackets (){}[] is validly nested and matched.",
        tests=[
            {"input": ["()"], "expected": True}, {"input": ["()[]{}"], "expected": True},
            {"input": ["(]"], "expected": False}, {"input": ["([)]"], "expected": False},
            {"input": ["{[]}"], "expected": True}, {"input": [""], "expected": True},
        ],
    ),
    Task(
        id="matrix_transpose", task_type="code", entry_point="transpose",
        prompt="Write a function transpose(matrix) that transposes a 2D matrix (list of lists).",
        tests=[
            {"input": [[[1, 2, 3], [4, 5, 6]]], "expected": [[1, 4], [2, 5], [3, 6]]},
            {"input": [[[1]]], "expected": [[1]]},
            {"input": [[[1, 2], [3, 4], [5, 6]]], "expected": [[1, 3, 5], [2, 4, 6]]},
        ],
    ),
    Task(
        id="rle_encode", task_type="code", entry_point="rle_encode",
        prompt="Write a function rle_encode(s) that performs run-length encoding. Example: 'aaabbc' -> 'a3b2c1'.",
        tests=[
            {"input": ["aaabbc"], "expected": "a3b2c1"},
            {"input": ["a"], "expected": "a1"},
            {"input": ["aabbcc"], "expected": "a2b2c2"},
            {"input": [""], "expected": ""},
        ],
    ),
    Task(
        id="merge_sorted", task_type="code", entry_point="merge_sorted",
        prompt="Write a function merge_sorted(a, b) that merges two sorted lists into one sorted list.",
        tests=[
            {"input": [[1, 3, 5], [2, 4, 6]], "expected": [1, 2, 3, 4, 5, 6]},
            {"input": [[], [1, 2]], "expected": [1, 2]},
            {"input": [[1], []], "expected": [1]},
            {"input": [[1, 1], [1, 1]], "expected": [1, 1, 1, 1]},
        ],
    ),
    Task(
        id="roman_to_int", task_type="code", entry_point="roman_to_int",
        prompt="Write a function roman_to_int(s) that converts a Roman numeral string to an integer. Handle subtractive notation (IV=4, IX=9, etc.).",
        tests=[
            {"input": ["III"], "expected": 3}, {"input": ["IV"], "expected": 4},
            {"input": ["IX"], "expected": 9}, {"input": ["XLII"], "expected": 42},
            {"input": ["MCMXCIV"], "expected": 1994}, {"input": ["LVIII"], "expected": 58},
        ],
    ),
    Task(
        id="spiral_order", task_type="code", entry_point="spiral_order",
        prompt="Write a function spiral_order(matrix) that returns all elements of a 2D matrix in spiral order (clockwise from top-left).",
        tests=[
            {"input": [[[1, 2, 3], [4, 5, 6], [7, 8, 9]]], "expected": [1, 2, 3, 6, 9, 8, 7, 4, 5]},
            {"input": [[[1, 2], [3, 4]]], "expected": [1, 2, 4, 3]},
            {"input": [[[1]]], "expected": [1]},
        ],
    ),
    Task(
        id="group_anagrams", task_type="code", entry_point="group_anagrams",
        prompt="Write a function group_anagrams(words) that groups a list of strings into lists of anagrams. Return a list of groups, each sorted, outer list sorted by first element.",
        tests=[
            {"input": [["eat", "tea", "tan", "ate", "nat", "bat"]], "expected": [["ate", "eat", "tea"], ["bat"], ["nat", "tan"]]},
            {"input": [["a"]], "expected": [["a"]]},
            {"input": [[""]], "expected": [[""]]},
        ],
    ),
    Task(
        id="longest_common_prefix", task_type="code", entry_point="longest_common_prefix",
        prompt="Write a function longest_common_prefix(strs) that returns the longest common prefix string among a list of strings. Return '' if no common prefix.",
        tests=[
            {"input": [["flower", "flow", "flight"]], "expected": "fl"},
            {"input": [["dog", "racecar", "car"]], "expected": ""},
            {"input": [["a"]], "expected": "a"},
            {"input": [["", "abc"]], "expected": ""},
        ],
    ),
    Task(
        id="int_to_roman", task_type="code", entry_point="int_to_roman",
        prompt="Write a function int_to_roman(num) that converts an integer (1-3999) to a Roman numeral string.",
        tests=[
            {"input": [3], "expected": "III"}, {"input": [4], "expected": "IV"},
            {"input": [9], "expected": "IX"}, {"input": [42], "expected": "XLII"},
            {"input": [1994], "expected": "MCMXCIV"}, {"input": [58], "expected": "LVIII"},
        ],
    ),
    Task(
        id="deep_get", task_type="code", entry_point="deep_get",
        prompt="Write a function deep_get(d, keys, default=None) that safely gets a nested value from a dict using a list of keys. Return default if any key is missing.",
        tests=[
            {"input": [{"a": {"b": {"c": 42}}}, ["a", "b", "c"]], "expected": 42},
            {"input": [{"a": {"b": 1}}, ["a", "x"]], "expected": None},
            {"input": [{}, ["a"]], "expected": None},
            {"input": [{"a": {"b": 2}}, []], "expected": {"a": {"b": 2}}},
        ],
    ),
    Task(
        id="chunk_list", task_type="code", entry_point="chunk",
        prompt="Write a function chunk(lst, size) that splits a list into chunks of the given size. The last chunk may be smaller.",
        tests=[
            {"input": [[1, 2, 3, 4, 5], 2], "expected": [[1, 2], [3, 4], [5]]},
            {"input": [[1, 2, 3], 3], "expected": [[1, 2, 3]]},
            {"input": [[1, 2, 3], 1], "expected": [[1], [2], [3]]},
            {"input": [[], 5], "expected": []},
        ],
    ),
    Task(
        id="pangram_check", task_type="code", entry_point="is_pangram",
        prompt="Write a function is_pangram(s) that returns True if the string contains every letter of the English alphabet at least once (case-insensitive).",
        tests=[
            {"input": ["The quick brown fox jumps over the lazy dog"], "expected": True},
            {"input": ["Hello world"], "expected": False},
            {"input": ["abcdefghijklmnopqrstuvwxyz"], "expected": True},
            {"input": [""], "expected": False},
        ],
    ),
    Task(
        id="binary_search", task_type="code", entry_point="binary_search",
        prompt="Write a function binary_search(arr, target) that returns the index of target in a sorted list, or -1 if not found.",
        tests=[
            {"input": [[1, 3, 5, 7, 9], 5], "expected": 2},
            {"input": [[1, 3, 5, 7, 9], 4], "expected": -1},
            {"input": [[1], 1], "expected": 0},
            {"input": [[], 5], "expected": -1},
            {"input": [[2, 4, 6, 8], 8], "expected": 3},
        ],
    ),
    Task(
        id="max_profit", task_type="code", entry_point="max_profit",
        prompt="Write a function max_profit(prices) that returns the maximum profit from buying and selling a stock once. You must buy before you sell. Return 0 if no profit is possible.",
        tests=[
            {"input": [[7, 1, 5, 3, 6, 4]], "expected": 5},
            {"input": [[7, 6, 4, 3, 1]], "expected": 0},
            {"input": [[1, 2]], "expected": 1},
            {"input": [[2, 1]], "expected": 0},
        ],
    ),
    Task(
        id="balanced_brackets", task_type="code", entry_point="min_add",
        prompt="Write a function min_add(s) that returns the minimum number of parentheses ('(' or ')') you must add to make the string of parentheses valid.",
        tests=[
            {"input": ["())"], "expected": 1},
            {"input": ["((("], "expected": 3},
            {"input": ["()"], "expected": 0},
            {"input": ["()))(("], "expected": 4},
            {"input": [""], "expected": 0},
        ],
    ),
]


def get_builtin_tasks(benchmark: str = "coding") -> list[Task]:
    """Return built-in tasks for the given benchmark."""
    if benchmark == "coding":
        return CODING_TASKS
    raise ValueError(f"Unknown benchmark: {benchmark!r}. Available: coding")
