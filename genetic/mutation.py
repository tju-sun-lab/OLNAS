

import random
import numpy as np
import copy
from utils import StatusUpdateTool, Utils



class Mutation(object):

    def __init__(self, individuals):#, prob_, _log

        self.individuals = copy.deepcopy(individuals)

    def do_mutation(self):
        # _stat_param = {'offspring_new':0, 'offspring_from_parent':0}
        indis = []

        if np.random.random() > 0.85:
            indi = self.chenge_all(self.individuals)
        else:
            indi = self.change_one(self.individuals)
        indis.append(indi)
        return indis

    def change_one(self, indi):

        mutation_pos = np.random.choice(indi.units_num)
        if mutation_pos == 6:
            func = indi.function(mutation_pos)
            indi.units[mutation_pos + 2] = f'    f = {func}'

        else:
            func = indi.function(mutation_pos)
            indi.units[mutation_pos + 2] = f'    v{mutation_pos} = {func}'
        return indi

    def chenge_all(self, indi):
        indi.initialize()
        return indi


if __name__ == '__main__':
    m = Mutation(None, None, None)
    m.do_mutation()
