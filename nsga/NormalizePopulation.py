import numpy as np


def normalize_population(pop, params):
    """
    Normalizes the population based on the ideal point and hyperplane intercepts.
    :param pop: List of individuals in the population
    :param params: Dictionary containing ideal point (zmin) and maximum point (zmax)
    :return: Updated population (pop) and parameters (params)
    """
    # Update ideal point
    params['zmin'] = update_ideal_point(pop, params.get('zmin'))

    # Calculate shifted objectives
    fp = np.array([ind.cost for ind in pop]).T - np.tile(params['zmin'], (len(pop), 1)).T

    # Perform scalarizing normalization
    params = perform_scalarizing(fp, params)

    # Find hyperplane intercepts
    a = find_hyperplane_intercepts(params['zmax'])

    # Normalize each individual's cost
    for i, ind in enumerate(pop):
        ind.normalized_cost = fp[:, i] / (a+1e-10)

    return pop, params


def update_ideal_point(pop, zmin):
    """
    Update the ideal point (zmin) using the current population's objective values.
    :param pop: List of individuals in the population
    :param zmin: Current ideal point
    :return: Updated ideal point (zmin)
    """
    current_costs = np.array([ind.cost for ind in pop]).T
    return np.min(current_costs, axis=1)
    # if zmin is None:
    #     return np.min(current_costs, axis=1)
    # else:
    #     return np.minimum(zmin, np.min(current_costs, axis=1))


def perform_scalarizing(fp, params):
    """
    Performs scalarizing for the normalization process (custom implementation based on NSGA-III).
    :param fp: Array of shifted objective values
    :param params: Dictionary containing zmax and other necessary parameters
    :return: Updated params with scalarized values
    """
    # Custom scalarization logic here
    params['zmax'] = np.max(fp, axis=1)
    return params


def find_hyperplane_intercepts(zmax):
    """
    Finds the hyperplane intercepts based on the maximum objective values (zmax).
    :param zmax: Array of maximum objective values
    :return: Intercepts (a) for normalization
    """
    w = np.ones(zmax.shape[0]) / (zmax+1e-10)
    a = 1 / w
    return a
