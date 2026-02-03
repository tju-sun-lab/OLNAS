import numpy as np
from nsga.NormalizePopulation import normalize_population
from nsga.NonDominatedSorting import non_dominated_sorting
from nsga.AssociateToReferencePoint import associate_to_reference_point

def sort_and_select_population(pop, params):
    """
    Sorts and selects population based on non-dominated sorting and reference point association.
    :param pop: List of individuals in the population
    :param params: Dictionary of parameters, including reference points and population size
    :return: Updated population (pop), fronts (F), and parameters (params)
    """

    # Normalize the population
    pop, params = normalize_population(pop, params)

    # Perform Non-Dominated Sorting
    pop, F = non_dominated_sorting(pop)

    n_pop = params['n_pop']
    if len(pop) == n_pop:
        return pop, F, params

    # Associate individuals to reference points
    pop, d, rho = associate_to_reference_point(pop, params)
    last_front = []
    newpop = []
    for l in range(len(F)):
        if len(newpop) + len(F[l]) > n_pop:
            last_front = F[l]
            break
        newpop.extend([pop[i] for i in F[l]])

    while True:
        # Find the reference point with minimum association count (rho)
        j = np.argmin(rho)

        # Collect individuals in the last front associated with reference point j
        associated_from_last_front = [i for i in last_front if pop[i].associated_ref == j]

        if not associated_from_last_front:
            rho[j] = np.inf
            continue

        # Select individual to add to the new population
        if rho[j] == 0:
            ddj = d[associated_from_last_front, j]
            new_member_ind = associated_from_last_front[np.argmin(ddj)]
        else:
            new_member_ind = np.random.choice(associated_from_last_front)

        # Add the selected member to the new population
        newpop.append(pop[new_member_ind])

        # Remove the added member from the last front
        last_front = [i for i in last_front if i != new_member_ind]

        # Update association count for reference point j
        rho[j] += 1

        if len(newpop) >= n_pop:
            break

    # Perform non-dominated sorting on the new population
    pop, F = non_dominated_sorting(newpop)

    return pop, F, params

# Supporting functions (normalize_population, non_dominated_sorting, associate_to_reference_point)
# need to be implemented based on the specific NSGA-III implementation.
