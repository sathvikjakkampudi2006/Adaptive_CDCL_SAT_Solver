import pytest

from solver.cnf_parser import CNFParser


def create_dimacs_file(tmp_path, content):
    """Create a temporary DIMACS CNF file."""

    file_path = tmp_path / "test.cnf"
    file_path.write_text(content, encoding="utf-8")

    return file_path


def test_basic_dimacs_parsing(tmp_path):

    content = """\
c Basic CNF example
p cnf 3 2
1 -2 0
2 3 0
"""

    file_path = create_dimacs_file(tmp_path, content)

    parser = CNFParser()
    result = parser.parse_file(file_path)

    assert result["num_variables"] == 3
    assert result["num_clauses"] == 2
    assert result["clauses"] == [[1, -2], [2, 3]]


def test_clause_spanning_multiple_lines(tmp_path):

    content = """\
p cnf 4 2
1 -2
3 0
-1
2 4 0
"""

    file_path = create_dimacs_file(tmp_path, content)

    result = CNFParser().parse_file(file_path)

    assert result["clauses"] == [
        [1, -2, 3],
        [-1, 2, 4]
    ]


def test_multiple_clauses_on_same_line(tmp_path):

    content = """\
p cnf 3 3
1 0 -2 3 0 2 -3 0
"""

    file_path = create_dimacs_file(tmp_path, content)

    result = CNFParser().parse_file(file_path)

    assert result["clauses"] == [
        [1],
        [-2, 3],
        [2, -3]
    ]


def test_empty_clause(tmp_path):

    content = """\
p cnf 2 2
1 0
0
"""

    file_path = create_dimacs_file(tmp_path, content)

    result = CNFParser().parse_file(file_path)

    assert result["clauses"] == [
        [1],
        []
    ]


def test_comments_and_blank_lines(tmp_path):

    content = """\
c First comment

c Second comment
p cnf 2 1

1 -2 0

"""

    file_path = create_dimacs_file(tmp_path, content)

    result = CNFParser().parse_file(file_path)

    assert result["num_variables"] == 2
    assert result["clauses"] == [[1, -2]]


def test_empty_formula(tmp_path):

    content = """\
p cnf 3 0
"""

    file_path = create_dimacs_file(tmp_path, content)

    result = CNFParser().parse_file(file_path)

    assert result["num_variables"] == 3
    assert result["num_clauses"] == 0
    assert result["clauses"] == []


def test_missing_header(tmp_path):

    content = """\
1 -2 0
"""

    file_path = create_dimacs_file(tmp_path, content)

    with pytest.raises(ValueError, match="before DIMACS header"):
        CNFParser().parse_file(file_path)


def test_invalid_header(tmp_path):

    content = """\
p cnf three 2
1 0
"""

    file_path = create_dimacs_file(tmp_path, content)

    with pytest.raises(ValueError, match="Non-integer"):
        CNFParser().parse_file(file_path)


def test_negative_header_values(tmp_path):

    content = """\
p cnf -2 1
"""

    file_path = create_dimacs_file(tmp_path, content)

    with pytest.raises(ValueError, match="Negative"):
        CNFParser().parse_file(file_path)


def test_duplicate_header(tmp_path):

    content = """\
p cnf 2 1
p cnf 2 1
"""

    file_path = create_dimacs_file(tmp_path, content)

    with pytest.raises(ValueError, match="Duplicate"):
        CNFParser().parse_file(file_path)


def test_invalid_literal(tmp_path):

    content = """\
p cnf 2 1
1 abc 0
"""

    file_path = create_dimacs_file(tmp_path, content)

    with pytest.raises(ValueError, match="Invalid literal"):
        CNFParser().parse_file(file_path)


def test_literal_outside_variable_range(tmp_path):

    content = """\
p cnf 2 1
3 -1 0
"""

    file_path = create_dimacs_file(tmp_path, content)

    with pytest.raises(ValueError, match="Invalid variable index"):
        CNFParser().parse_file(file_path)


def test_missing_clause_terminator(tmp_path):

    content = """\
p cnf 2 1
1 -2
"""

    file_path = create_dimacs_file(tmp_path, content)

    with pytest.raises(ValueError, match="terminating 0"):
        CNFParser().parse_file(file_path)


def test_clause_count_mismatch(tmp_path):

    content = """\
p cnf 3 3
1 0
2 0
"""

    file_path = create_dimacs_file(tmp_path, content)

    with pytest.raises(ValueError, match="Expected 3 clauses"):
        CNFParser().parse_file(file_path)


def test_more_clauses_than_declared(tmp_path):

    content = """\
p cnf 2 1
1 0
2 0
"""

    file_path = create_dimacs_file(tmp_path, content)

    with pytest.raises(ValueError, match="More clauses"):
        CNFParser().parse_file(file_path)


def test_parser_can_be_reused(tmp_path):

    first_file = create_dimacs_file(
        tmp_path,
        """\
p cnf 3 2
1 0
2 3 0
"""
    )

    parser = CNFParser()
    first_result = parser.parse_file(first_file)

    assert first_result["num_variables"] == 3
    assert len(first_result["clauses"]) == 2

    second_file = tmp_path / "second.cnf"
    second_file.write_text(
        """\
p cnf 2 1
-1 2 0
""",
        encoding="utf-8"
    )

    second_result = parser.parse_file(second_file)

    assert second_result["num_variables"] == 2
    assert second_result["num_clauses"] == 1
    assert second_result["clauses"] == [[-1, 2]]
    