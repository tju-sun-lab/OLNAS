def non_dominated_sorting(pop):
    """
    Performs non-dominated sorting on the population.
    :param pop: List of individuals in the population
    :return: Updated population with rank and domination info, and list of fronts (F)
    """
    n_pop = len(pop)

    # Initialize domination set and count for each individual
    for ind in pop:
        ind.domination_set = []
        ind.dominated_count = 0

    F = [[]]  # First front (F[0])

    # Calculate domination count and domination set
    for i in range(n_pop):
        for j in range(i + 1, n_pop):
            p = pop[i]
            q = pop[j]

            if dominates(p.cost, q.cost):
                p.domination_set.append(j)
                q.dominated_count += 1

            elif dominates(q.cost, p.cost):
                q.domination_set.append(i)
                p.dominated_count += 1

            pop[i], pop[j] = p, q  # Update individuals with domination info

        # Add individuals with no dominators to the first front
        if pop[i].dominated_count == 0:
            F[0].append(i)
            pop[i].rank = 0

    # Generate subsequent fronts
    k = 0
    while F[k]:
        Q = []  # Next front

        for i in F[k]:
            p = pop[i]

            for j in p.domination_set:
                q = pop[j]
                q.dominated_count -= 1

                if q.dominated_count == 0:
                    Q.append(j)
                    q.rank = k + 1

                pop[j] = q  # Update individual q

        if len(Q) == 0:
            break
        F.append(Q)
        k += 1

    return pop, F


def dominates(cost_p, cost_q):
    """
    Checks if individual p dominates individual q.
    :param cost_p: Cost of individual p
    :param cost_q: Cost of individual q
    :return: True if p dominates q, False otherwise
    """
    return all(cp <= cq for cp, cq in zip(cost_p, cost_q)) and any(cp < cq for cp, cq in zip(cost_p, cost_q))
