import numpy as np
import matplotlib.pyplot as plt
from nsga.GenerateReferencePoints import generate_reference_points
from nsga.SortAndSelectPopulation import sort_and_select_population
from nsga.NormalizePopulation import normalize_population
from nsga.NonDominatedSorting import non_dominated_sorting
from nsga.AssociateToReferencePoint import associate_to_reference_point

class NS_pops:
    def __init__(self, pop):
        self.cost = pop.cost
        self.id = pop.id
        self.rank = None
        self.domination_set = []
        self.dominated_count = 0
        self.normalized_cost = None
        self.associated_ref = None
        self.distance_to_associated_ref = None

def NSGA(pop):
    n_division = 10
    re_pop = []
    NS_pop = []
    zr = generate_reference_points(3, n_division).T
    params = {
        'n_pop': 1,
        'zr': zr,
        'n_zr': zr.shape[1],
        'zmin': None,
        'zmax': None,
        'smin': None
    }
    for indi in pop:
        NS_pop.append(NS_pops(indi))
    # Normalize the population
    NS_pop, params = normalize_population(NS_pop, params)

    # Perform Non-Dominated Sorting
    NS_pop, F = non_dominated_sorting(NS_pop)

    n_pop = 1
    if len(NS_pop) == n_pop:
        for indi in NS_pop:
            for ind in pop:
                if ind.id == indi.id:
                    re_pop.append(ind)
        return re_pop, F, params

    # Associate individuals to reference points
    NS_pop, d, rho = associate_to_reference_point(NS_pop, params)
    last_front = []
    newpop = []
    for l in range(len(F)):
        if len(newpop) + len(F[l]) >= n_pop:
            last_front = F[l]
            break
        newpop.extend([NS_pop[i] for i in F[l]])

    while True:
        # Find the reference point with minimum association count (rho)
        j = np.argmin(rho)

        # Collect individuals in the last front associated with reference point j
        associated_from_last_front = [i for i in last_front if NS_pop[i].associated_ref == j]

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
        newpop.append(NS_pop[new_member_ind])

        # Remove the added member from the last front
        last_front = [i for i in last_front if i != new_member_ind]

        # Update association count for reference point j
        rho[j] += 1

        if len(newpop) >= n_pop:
            break

    # Perform non-dominated sorting on the new population
    NS_pop, F = non_dominated_sorting(newpop)
    for indi in NS_pop:
        for ind in pop:
            if ind.id == indi.id:
                re_pop.append(ind)
    return re_pop, F, params

