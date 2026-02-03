import numpy as np


def associate_to_reference_point(pop, params):
    """
    Associates each individual in the population to a reference point.
    :param pop: List of individuals in the population
    :param params: Dictionary containing reference points (Zr) and their count (nZr)
    :return: Updated population with reference associations, distance matrix d, and reference point usage count rho
    """
    Zr = params['zr']
    nZr = params['n_zr']

    # Initialize usage count for each reference point
    rho = np.zeros(nZr)

    # Initialize distance matrix
    d = np.zeros((len(pop), nZr))

    # Associate each individual with the closest reference point
    for i, ind in enumerate(pop):
        for j in range(nZr):
            # Normalize the reference point vector
            w = Zr[:, j] / np.linalg.norm(Zr[:, j])
            z = ind.normalized_cost
            # Calculate perpendicular distance
            d[i, j] = np.linalg.norm(z - np.dot(w, z) * w)

        # Find the closest reference point
        dmin = np.min(d[i, :])
        jmin = np.argmin(d[i, :])

        # Update individual's associated reference point and distance
        ind.associated_ref = jmin
        ind.distance_to_associated_ref = dmin
        rho[jmin] += 1  # Increment the count for the associated reference point

    return pop, d, rho
