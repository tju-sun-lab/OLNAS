import numpy as np
import hashlib
import copy
import configparser
import torch
import random
class Unit(object):
    def __init__(self, number):
        self.number = number

class StatusUpdateTool(object):


    @classmethod
    def __read_ini_file(cls, section, key):
        config = configparser.ConfigParser()
        config.read('global.ini')
        return config.get(section, key)




class Individual(object):
    def __init__(self, params, indi_no):
        self.acc = -1.0
        self.hardware_energy = -1
        self.reliability = -1
        self.cost = self.cost_function([self.acc, self.reliability, self.hardware_energy])
        # self.acc = 99.0
        self.id = indi_no # for record the id of current individual
        self.inherit_id = None # for record the latest number of basic unit
        #self.num_conv = params['num_conv']
        self.units = []
        self.units_num = []
        self.params = params
        self.wx = int(self.id[-1:])

    # Problem Definition
    def cost_function(self, x):
        # Define objectives
        z1 = -x[0]
        z2 = -x[1]
        z3 = x[2]

        # Return the objective values as a numpy array (column vector style)
        if self.acc < 0.11:
            z2 = 0
            z3 = 99999
        return np.array([z1, z2, z3])

    def reset_acc(self):
        self.acc = -1
        self.hardware_energy = -1
        self.reliability = -1
        self.cost = []

    def set_cost(self):
        self.cost = self.cost_function([self.acc, self.reliability, self.hardware_energy])

    def initialize(self):
        self.units = self.calculate_F()
        return self.units

    def update_wx(self, j):
        self.units[2] = f'    wx = {j}'

    def calculate_F(self):

        _str_head = []
        _str = []
        _str_tail = []
        _str_head.append('def func(x, w):')
        _str_head.append('    f=v1=v2=v3=v4=v5 = 0')
        _str_head.append(f'    wx = {self.wx}')
        func = self.function(1)
        _str.append(f'    v1 = {func}')
        func = self.function(2)
        _str.append(f'    v2 = {func}')
        func = self.function(3)
        _str.append(f'    v3 = {func}')
        func = self.function(4)
        _str.append(f'    v4 = {func}')
        func = self.function(5)
        _str.append(f'    v5 = {func}')
        func = self.function(6)
        _str.append(f'    f = {func}')

        _str_tail.append('    return f, wx')

        return _str_head+_str+_str_tail

    def function(self, num):
        op = self.random_op()
        v = self.random_v(op, num)
        if len(v) == 2:
            op_name = f'OP_{op}({v[0]}, {v[1]})'
        else:
            op_name = f'OP_{op}({v[0]})'
        return op_name

    def random_op(self):

        return np.random.choice(self.params['operation_number'])
    def random_v(self, op, num):
        v = []
        optype = 0
        all_v = ['x','w','v1','v2','v3','v4','v5','f']
        if op in [6, 7, 8, 9, 10, 11]:
            optype = 1
        else:
            optype = 2

        if optype == 1:
            v.append(np.random.choice(all_v[:num+1]))
        else:
            v.append(np.random.choice(all_v[:num+1]))
            v.append(np.random.choice(all_v[:num+1]))
        return v


    def uuid(self):
        _str = []
        # for unit in self.units:
        f = ['from operations import OP_1,OP_2,OP_3,OP_4,OP_5,OP_6,OP_7,OP_8,OP_9,OP_10,OP_11']
        f.extend(self.units)
        function_code = "\n".join(f)
        scope = {}
        exec(function_code, scope)

        torch.manual_seed(42)
        test_w = torch.randn(10, 15).unsqueeze(2)
        test_x = torch.randn(15, 20).unsqueeze(0)

        out = scope['func'](test_x, test_w)
        outt = (out[0].sum(1), out[1])
        _str = str(outt)
        _final_str_ = _str
        _final_utf8_str_= _final_str_.encode('utf-8')
        _hash_key = hashlib.sha224(_final_utf8_str_).hexdigest()
        return _hash_key, _final_str_

    def __str__(self):
        _str = []
        _str.append('indi:%s' % (self.id))
        _str.append('Acc:%.5f' % (self.acc))
        _str.extend(self.units)
        return '\n'.join(_str)

class Population(object):
    def __init__(self, params):
        self.number_id = 0 # for record how many individuals have been generated
        self.pop_size = params['pop_start_size']
        self.params = params
        self.individuals = []

    def initialize(self):
        for i in range(self.pop_size):
            indi_no = 'indi%04d-%d' % (i, 1)
            indi_ = Individual(self.params, indi_no)
            indi_.initialize()
            for j in range(1, 4):
                indi = copy.deepcopy(indi_)
                indi_no = 'indi%04d-%d' % (i, j)
                indi.id = indi_no
                indi.wx = j
                indi.update_wx(j)
                self.individuals.append(indi)

    def create_from_offspring(self, offsprings):
        for indi_ in offsprings:
            for j in range(1, 4):
                indi = copy.deepcopy(indi_)
                indi_no = 'indi%04d-%d' % (int(indi.id[4:]), j)
                indi.id = indi_no
                indi.wx = j
                indi.update_wx(j)
                self.individuals.append(indi)

            # self.individuals.append(indi)

    def get_acc(self):
        acc = []
        for indi in self.individuals:
            if indi.acc != 0:
                acc.append(indi.acc)
        return np.mean(acc)

    def __str__(self):
        _str = []
        for ind in self.individuals:
            _str.append(str(ind))
            _str.append('-'*100)

        return '\n'.join(_str) + '\n'




