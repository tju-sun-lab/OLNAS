import numpy as np


def generate_reference_points(m, p):
    """
    Generate reference points for NSGA-III.
    :param m: Number of objectives
    :param p: Number of divisions
    :return: Reference points matrix
    """
    zr = get_fixed_row_sum_integer_matrix(m, p) / p
    return zr


def get_fixed_row_sum_integer_matrix(m, row_sum):
    """
    Recursive function to generate integer matrices with fixed row sums.
    :param m: Number of columns
    :param row_sum: The target sum for each row
    :return: Matrix where each row has a fixed sum of row_sum
    """
    if m < 1:
        raise ValueError("m cannot be less than 1.")

    if not isinstance(m, int):
        raise ValueError("m must be an integer.")

    if m == 1:
        return np.array([[row_sum]])

    a = []
    for i in range(row_sum + 1):
        b = get_fixed_row_sum_integer_matrix(m - 1, row_sum - i)
        a.extend(np.hstack((i * np.ones((b.shape[0], 1)), b)))

    return np.array(a)
