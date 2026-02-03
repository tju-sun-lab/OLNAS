
from utils import StatusUpdateTool, Utils, Log
from genetic.population import Population
from genetic.evaluate import FitnessEvaluate
from genetic.mutation import Mutation
# from genetic.selection_operator import Selection
from nsga.nsga import NSGA
import numpy as np
import random
import copy
import re


def select_highest_accuracy(items):
    # 创建字典用于按ID前四位分组
    groups = {}

    for item in items:
        # 提取ID的前四位（假设ID格式如"0001-1"）
        id_prefix = item.id[:-2]

        # 如果该分组不存在，则创建新分组
        if id_prefix not in groups:
            groups[id_prefix] = []

        # 将元素添加到对应分组
        groups[id_prefix].append(item)

    # 存储结果的数组
    result = []

    # 遍历每个分组，选出准确率最高的元素
    for group in groups.values():
        # 按准确率降序排序，取第一个（准确率最高的）
        highest = max(group, key=lambda x: x.acc)
        result.append(highest)

    return result

class EvolveCNN(object):
    def __init__(self, params):
        self.params = params
        self.pops = None
        self.all_pops = None

    def initialize_population(self):
        StatusUpdateTool.begin_evolution()
        pops = Population(params)
        self.all_pops = Population(params)
        pops.initialize()
        self.pops = pops

        # Utils.save_population_at_begin(str(pops))

    def fitness_evaluate(self):
        fitness = FitnessEvaluate(params, self.pops.individuals, Log)
        fitness.generate_to_python_file() 
        fitness.evaluate()

        self.pops.individuals = select_highest_accuracy(self.pops.individuals)
        Utils.save_population_at_begin(str(self.pops))
        # Utils.save_fitness_to_cache(self.pops.individuals)
        self.all_pops.individuals.extend(self.pops.individuals)
        while len(self.all_pops.individuals) > self.params['pop_max_size']:
            self.all_pops.individuals.pop(0)


    # def crossover_and_mutation(self):
    #     cm = CrossoverAndMutation(self.params['genetic_prob'][0], self.params['genetic_prob'][1], Log, self.pops.individuals, _params={'gen_no': self.pops.gen_no})
    #     offspring = cm.process()
    #     self.parent_pops = copy.deepcopy(self.pops)
    #     self.pops.individuals = copy.deepcopy(offspring)

    def environment_selection(self):
        new_indi = []
        for _ in range(1):#
            indi_list = random.sample(self.all_pops.individuals, 10)
            p_indi, _, _ = NSGA(indi_list)

            mutation = Mutation(p_indi[0])
            new = mutation.do_mutation()
            new_indi.extend(new)
        for i in range(len(new_indi)):
            indi_no = 'indi%04d' % (self.params['gen_no'])
            new_indi[i].id = indi_no
            new_indi[i].reset_acc()
            self.params['gen_no'] += 1
        next_gen_pops = Population(self.params)
        next_gen_pops.create_from_offspring(new_indi)
        self.pops = next_gen_pops

    def do_work(self, max_gen):
        Log.info('*'*25)
        if StatusUpdateTool.is_evolution_running():
            Log.info('Initialize from existing population data')
            gen_no = Utils.get_newest_file_based_on_prefix('begin')
            if gen_no is not None:
                Log.info('Initialize from %d-th generation'%(gen_no))
                pops = Utils.load_population('begin', gen_no)
                self.pops = pops
                self.all_pops = Population(params)
                # self.all_pops = self.pops
            else:
                raise ValueError('The running flag is set to be running, but there is no generated population stored')
        else:
            gen_no = params['pop_start_size']-1
            Log.info('Initialize...')
            self.initialize_population()
        Log.info('EVOLVE[%d-gen]-Begin to evaluate the fitness'%(gen_no))
        self.fitness_evaluate()
        Log.info('EVOLVE[%d-gen]-Finish the evaluation'%(gen_no))
        gen_no += 1
        self.params['gen_no'] = gen_no
        for curr_gen in range(gen_no, max_gen):
 
            self.environment_selection()
            Log.info('EVOLVE[%d-gen]-Finish the environment selection' % (curr_gen))


            Log.info('EVOLVE[%d-gen]-Begin to evaluate the fitness'%(curr_gen))
            self.fitness_evaluate()
            Log.info('EVOLVE[%d-gen]-Finish the evaluation'%(curr_gen))

        StatusUpdateTool.end_evolution()
if __name__ == '__main__':
    params = StatusUpdateTool.get_init_params()
    np.random.seed(66)#42
    evoCNN = EvolveCNN(params)
    evoCNN.do_work(max_gen=99999)



