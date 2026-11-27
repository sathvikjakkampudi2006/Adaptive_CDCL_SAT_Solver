import math
from collections.abc import Iterable


def extract_cnf_features(num_variables, clauses):
    """
    Extract numerical structural features from a CNF formula.

    Parameters
    ----------
    num_variables : int
        Total number of variables in the formula.

    clauses : iterable of iterables
        CNF clauses represented as lists of signed integers.
        Positive integer  -> positive literal
        Negative integer  -> negative literal

        Example:
            [[1, -2], [2], [-1, 3]]

    Returns
    -------
    dict
        Dictionary containing numerical features of the CNF formula.
    """

    # --------------------------------------------------
    # 1. INPUT VALIDATION
    # --------------------------------------------------

    if isinstance(num_variables, bool) or not isinstance(num_variables, int):
        raise TypeError("num_variables must be an integer")

    if num_variables < 0:
        raise ValueError("num_variables cannot be negative")

    if isinstance(clauses, (str, bytes)) or not isinstance(clauses, Iterable):
        raise TypeError("clauses must be an iterable of clauses")

    clauses = list(clauses)

    normalized_clauses = []

    for clause in clauses:

        if isinstance(clause, (str, bytes)) or not isinstance(clause, Iterable):
            raise TypeError("Each clause must be an iterable of literals")

        normalized_clause = []

        for literal in clause:

            if isinstance(literal, bool) or not isinstance(literal, int):
                raise TypeError("Literals must be integers")

            if literal == 0:
                raise ValueError("Literal 0 is not allowed in a clause")

            if abs(literal) > num_variables:
                raise ValueError(
                    f"Literal {literal} exceeds the declared variable count"
                )

            normalized_clause.append(literal)

        normalized_clauses.append(normalized_clause)

    # --------------------------------------------------
    # 2. BASIC FORMULA FEATURES
    # --------------------------------------------------

    number_of_variables = num_variables
    number_of_clauses = len(normalized_clauses)

    total_literal_occurrences = sum(
        len(clause) for clause in normalized_clauses
    )

    clause_to_variable_ratio = (
        number_of_clauses / number_of_variables
        if number_of_variables > 0 else 0.0
    )

    # --------------------------------------------------
    # 3. CLAUSE LENGTH FEATURES
    # --------------------------------------------------

    clause_lengths = [
        len(clause) for clause in normalized_clauses
    ]

    if clause_lengths:

        average_clause_length = (
            sum(clause_lengths) / len(clause_lengths)
        )

        minimum_clause_length = min(clause_lengths)
        maximum_clause_length = max(clause_lengths)

        variance = sum(
            (length - average_clause_length) ** 2
            for length in clause_lengths
        ) / len(clause_lengths)

        clause_length_std = math.sqrt(variance)

        sorted_lengths = sorted(clause_lengths)
        middle = len(sorted_lengths) // 2

        if len(sorted_lengths) % 2 == 0:
            median_clause_length = (
                sorted_lengths[middle - 1] +
                sorted_lengths[middle]
            ) / 2
        else:
            median_clause_length = sorted_lengths[middle]

    else:

        average_clause_length = 0.0
        minimum_clause_length = 0
        maximum_clause_length = 0
        clause_length_std = 0.0
        median_clause_length = 0.0

    # --------------------------------------------------
    # 4. CLAUSE TYPE DISTRIBUTION
    # --------------------------------------------------

    unit_clauses = sum(
        1 for clause in normalized_clauses
        if len(clause) == 1
    )

    binary_clauses = sum(
        1 for clause in normalized_clauses
        if len(clause) == 2
    )

    empty_clauses = sum(
        1 for clause in normalized_clauses
        if len(clause) == 0
    )

    unit_clause_ratio = (
        unit_clauses / number_of_clauses
        if number_of_clauses > 0 else 0.0
    )

    binary_clause_ratio = (
        binary_clauses / number_of_clauses
        if number_of_clauses > 0 else 0.0
    )

    empty_clause_ratio = (
        empty_clauses / number_of_clauses
        if number_of_clauses > 0 else 0.0
    )

    # --------------------------------------------------
    # 5. POSITIVE AND NEGATIVE LITERAL DISTRIBUTION
    # --------------------------------------------------

    positive_literals = 0
    negative_literals = 0

    for clause in normalized_clauses:

        for literal in clause:

            if literal > 0:
                positive_literals += 1
            else:
                negative_literals += 1

    positive_literal_ratio = (
        positive_literals / total_literal_occurrences
        if total_literal_occurrences > 0 else 0.0
    )

    negative_literal_ratio = (
        negative_literals / total_literal_occurrences
        if total_literal_occurrences > 0 else 0.0
    )

    # --------------------------------------------------
    # 6. VARIABLE OCCURRENCE STATISTICS
    # --------------------------------------------------

    variable_occurrences = [0] * (number_of_variables + 1)

    for clause in normalized_clauses:

        for literal in clause:

            variable = abs(literal)
            variable_occurrences[variable] += 1

    # Include declared variables that do not occur in any clause.
    occurrence_counts = variable_occurrences[1:]

    appearing_variables = sum(
        1 for count in occurrence_counts if count > 0
    )

    zero_occurrence_variables = (
        number_of_variables - appearing_variables
    )

    if occurrence_counts:

        average_variable_occurrences = (
            sum(occurrence_counts) / number_of_variables
        )

        minimum_variable_occurrences = min(occurrence_counts)
        maximum_variable_occurrences = max(occurrence_counts)

        occurrence_variance = sum(
            (count - average_variable_occurrences) ** 2
            for count in occurrence_counts
        ) / number_of_variables

        variable_occurrence_std = math.sqrt(occurrence_variance)

    else:

        average_variable_occurrences = 0.0
        minimum_variable_occurrences = 0
        maximum_variable_occurrences = 0
        variable_occurrence_std = 0.0

    zero_occurrence_variable_ratio = (
        zero_occurrence_variables / number_of_variables
        if number_of_variables > 0 else 0.0
    )

    appearing_variable_ratio = (
        appearing_variables / number_of_variables
        if number_of_variables > 0 else 0.0
    )

    # --------------------------------------------------
    # 7. FINAL FEATURE VECTOR
    # --------------------------------------------------

    features = {

        # Formula size
        "num_variables": number_of_variables,
        "num_clauses": number_of_clauses,
        "total_literal_occurrences": total_literal_occurrences,
        "clause_variable_ratio": clause_to_variable_ratio,

        # Clause lengths
        "average_clause_length": average_clause_length,
        "median_clause_length": median_clause_length,
        "minimum_clause_length": minimum_clause_length,
        "maximum_clause_length": maximum_clause_length,
        "clause_length_std": clause_length_std,

        # Clause distribution
        "unit_clauses": unit_clauses,
        "binary_clauses": binary_clauses,
        "empty_clauses": empty_clauses,
        "unit_clause_ratio": unit_clause_ratio,
        "binary_clause_ratio": binary_clause_ratio,
        "empty_clause_ratio": empty_clause_ratio,

        # Literal distribution
        "positive_literals": positive_literals,
        "negative_literals": negative_literals,
        "positive_literal_ratio": positive_literal_ratio,
        "negative_literal_ratio": negative_literal_ratio,

        # Variable occurrence statistics
        "appearing_variables": appearing_variables,
        "zero_occurrence_variables": zero_occurrence_variables,
        "appearing_variable_ratio": appearing_variable_ratio,
        "zero_occurrence_variable_ratio": zero_occurrence_variable_ratio,
        "average_variable_occurrences": average_variable_occurrences,
        "minimum_variable_occurrences": minimum_variable_occurrences,
        "maximum_variable_occurrences": maximum_variable_occurrences,
        "variable_occurrence_std": variable_occurrence_std,
    }

    return features
