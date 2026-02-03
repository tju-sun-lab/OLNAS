import configparser
import os
import numpy as np
from subprocess import Popen, PIPE
from genetic.population import Population, Individual
import logging
import sys
import multiprocessing
import time
import re
from pathlib import Path
import itertools
class StatusUpdateTool(object):
    @classmethod
    def clear_config(cls):
        config = configparser.ConfigParser()
        config.read('global.ini')
        secs = config.sections()
        for sec_name in secs:
            if sec_name == 'evolution_status' or sec_name == 'gpu_running_status':
                item_list = config.options(sec_name)
                for item_name in item_list:
                    config.set(sec_name, item_name, " ")
        config.write(open('global.ini', 'w'))

    @classmethod
    def __write_ini_file(cls, section, key, value):
        config = configparser.ConfigParser()
        config.read('global.ini')
        config.set(section, key, value)
        config.write(open('global.ini', 'w'))

    @classmethod
    def __read_ini_file(cls, section, key):
        config = configparser.ConfigParser()
        config.read('global.ini')
        return config.get(section, key)

    @classmethod
    def begin_evolution(cls):
        section = 'evolution_status'
        key = 'IS_RUNNING'
        cls.__write_ini_file(section, key, "1")

    @classmethod
    def end_evolution(cls):
        section = 'evolution_status'
        key = 'IS_RUNNING'
        cls.__write_ini_file(section, key, "0")

    @classmethod
    def is_evolution_running(cls):
        rs = cls.__read_ini_file('evolution_status', 'IS_RUNNING')
        if rs == '1':
            return True
        else:
            return False



    @classmethod
    def get_available_gpu(cls):
        rs = cls.__read_ini_file('settings', 'available_gpu')
        available_gpus = []
        for i in rs.split(','):
            available_gpus.append(int(i))
        return available_gpus


    @classmethod
    def get_pop_start_size(cls):
        rs = cls.__read_ini_file('settings', 'pop_start_size')
        return int(rs)


    @classmethod
    def get_pop_max_size(cls):
        rs = cls.__read_ini_file('settings', 'pop_max_size')
        return int(rs)

    @classmethod
    def get_pop_select_size(cls):
        rs = cls.__read_ini_file('settings', 'pop_select_size')
        return int(rs)


    @classmethod
    def get_operation_number(cls):
        rs = cls.__read_ini_file('settings', 'operation_number').split(',')
        p = [int(i) for i in rs]
        return p


    @classmethod
    def get_init_params(cls):
        params = {}
        params['pop_start_size'] = cls.get_pop_start_size()
        params['pop_max_size'] = cls.get_pop_max_size()
        params['pop_select_size'] = cls.get_pop_select_size()
        params['operation_number'] = cls.get_operation_number()
        params['available_gpu'] = cls.get_available_gpu()

        return params



class Log(object):
    _logger = None

    @classmethod
    def __get_logger(cls):
        if Log._logger is None:
            logger = logging.getLogger("EvoCNN")
            formatter = logging.Formatter('%(asctime)s %(levelname)-8s: %(message)s')
            file_handler = logging.FileHandler("main.log")
            file_handler.setFormatter(formatter)

            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.formatter = formatter
            logger.addHandler(file_handler)
            logger.addHandler(console_handler)
            logger.setLevel(logging.INFO)
            Log._logger = logger
            return logger
        else:
            return Log._logger

    @classmethod
    def info(cls, _str):
        cls.__get_logger().info(_str)

    @classmethod
    def warn(cls, _str):
        cls.__get_logger().warn(_str)


class GPUTools(object):

    @classmethod
    def _get_equipped_gpu_ids_and_used_gpu_info(cls):
        p = Popen('nvidia-smi', stdout=PIPE)
        output_info = p.stdout.read().decode('UTF-8')
        lines = output_info.split(os.linesep)
        equipped_gpu_ids = []
        gpu_list = []
        for i, line_info in enumerate(lines):
            if not line_info.startswith(' '):
                if 'GeForce' in line_info:

                    gpu_info = lines[i+1].split(' ')
                    for info in gpu_info:
                        if '%' in info:
                            gpu_list.append(info)
                    rate = int(gpu_list[-1][:-1])
                    if rate < 50:
                        equipped_gpu_ids.append(line_info.strip().split(' ', 4)[3])

            else:
                break

        gpu_info_list = []
        for line_no in range(len(lines) - 3, -1, -1):
            if lines[line_no].startswith('|==='):
                break
            else:
                gpu_info_list.append(lines[line_no][1:-1].strip())

        return equipped_gpu_ids, gpu_info_list

    @classmethod
    def get_available_gpu_ids(cls):
        permitted_gpu = StatusUpdateTool.get_available_gpu()
        permitted_gpu = [str(i) for i in permitted_gpu]
        equipped_gpu_ids, gpu_info_list = cls._get_equipped_gpu_ids_and_used_gpu_info()

        unused_gpu_ids = []
        for id_ in permitted_gpu:
            if id_ in equipped_gpu_ids:
                unused_gpu_ids.append(id_)

        return unused_gpu_ids

    @classmethod
    def detect_available_gpu_id(cls):
        unused_gpu_ids = cls.get_available_gpu_ids()
        if len(unused_gpu_ids) == 0:
            Log.info('GPU_QUERY-No available GPU')
            return None
        else:
            Log.info('GPU_QUERY-Available GPUs are: [%s], choose GPU#%s to use' % (
            ','.join(unused_gpu_ids), unused_gpu_ids[0]))
            return int(unused_gpu_ids[0])

    @classmethod
    def all_gpu_available(cls):
        _, gpu_info_list = cls._get_equipped_gpu_ids_and_used_gpu_info()

        used_gpu_ids = []
        allused_gpu_ids = []

        for each_used_info in gpu_info_list:
            if 'python' in each_used_info:
                allused_gpu_ids.append((each_used_info.strip().split(' ', 1)[0]))

        permitted_gpu = StatusUpdateTool.get_available_gpu()
        permitted_gpu = [str(i) for i in permitted_gpu]
        for gpuid in allused_gpu_ids:
            if gpuid in permitted_gpu:
                used_gpu_ids.append(gpuid)
        if len(used_gpu_ids) == 0:
            Log.info('GPU_QUERY-None of the GPU is occupied')
            return True
        else:
            Log.info('GPU_QUERY- GPUs [%s] are occupying' % (','.join(used_gpu_ids)))
            return False


class Utils(object):
    _lock = multiprocessing.Lock()

    @classmethod
    def get_lock_for_write_fitness(cls):
        return cls._lock

    @classmethod
    def load_cache_data(cls):
        file_name = './populations/cache.txt'
        _map = {}
        if os.path.exists(file_name):
            f = open(file_name, 'r')
            for each_line in f:
                rs_ = each_line.strip().split(';')
                _map[rs_[0]] = [float(rs_[1]), float(rs_[2]), float(rs_[3]), rs_[4]]
            f.close()
        return _map

    # @classmethod
    # def load_cache1_data(cls):
    #     file_name = './populations/cache1.txt'
    #     _map = {}
    #     if os.path.exists(file_name):
    #         f = open(file_name, 'r')
    #         for each_line in f:
    #             rs_ = each_line.strip().split(';')
    #             _map[rs_[0]] = [float(rs_[1]), float(rs_[2]), float(rs_[3]), float(rs_[4]), rs_[5]]
    #         f.close()
    #     return _map

    # @classmethod
    # def load_cache2_data(cls):
    #     file_name = './populations/cache2.txt'
    #     _map = {}
    #     if os.path.exists(file_name):
    #         f = open(file_name, 'r')
    #         for each_line in f:
    #             rs_ = each_line.strip().split(';')
    #             _map[rs_[0]] = [float(rs_[1]), float(rs_[2]), float(rs_[3]), float(rs_[4]), rs_[5]]
    #         f.close()
    #     return _map

    @classmethod
    def save_fitness_to_cache(cls, individuals):
        _map = cls.load_cache_data()
        for indi in individuals:
            _key, _str = indi.uuid()
            _acc = indi.acc
            _reliability = indi.reliability
            _hardware_energy = indi.hardware_energy
            _id = indi.id
            if _key not in _map:
                Log.info('Add record into cache, id:%s, acc:%.5f' % (_id, _acc))
                f = open('./populations/cache.txt', 'a+')
                _str = '%s;%.5f;%.5f;%.3f;%s\n' % (_key, _acc, _reliability, _hardware_energy, _id)
                f.write(_str)
                f.close()



    @classmethod
    def save_fitness_to_cache1(cls, individuals):
        _map = cls.load_cache_data()
        _map1 = cls.load_cache1_data()
        for indi in individuals:
            _key, _str = indi.uuid()
            _acc = indi.acc
            _reliability = indi.reliability
            _hardware_energy = indi.hardware_energy
            _hardware_area = indi.hardware_area
            _id = indi.id
            if _key in _map and _acc - float(_map[_key][0]) > 0.01 and _key not in _map1:

                Log.info('Add record into cache1, id:%s, acc:%.5f' % (_key, _acc))
                f = open('./populations/cache1.txt', 'a+')
                _str = '%s;%.5f;%.5f;%.3f;%.3f;%s\n' % (_key, _acc, _reliability, _hardware_energy, _hardware_area, _id)
                f.write(_str)
                f.close()
                # _map[_key] = _acc

    @classmethod
    def save_fitness_to_cache2(cls, individuals):
        _map = cls.load_cache_data()
        _map1 = cls.load_cache1_data()
        _map2 = cls.load_cache2_data()
        for indi in individuals:
            _key, _str = indi.uuid()
            _acc = indi.acc
            _reliability = indi.reliability
            _hardware_energy = indi.hardware_energy
            _hardware_area = indi.hardware_area
            _id = indi.id
            if _key in _map1 and _acc - float(_map1[_key][0]) > 0.01 and _key not in _map2:
                Log.info('Add record into cache1, id:%s, acc:%.5f' % (_key, _acc))
                f = open('./populations/cache2.txt', 'a+')
                _str = '%s;%.5f;%.5f;%.3f;%.3f;%s\n' % (_key, _acc, _reliability, _hardware_energy, _hardware_area, _id)
                f.write(_str)
                f.close()
                # _map[_key] = _acc

    @classmethod
    def save_population_at_begin(cls, _str):
        file_name = './populations/begin.txt'
        file_path = Path(file_name)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.touch(exist_ok=True)

        with open(file_name, 'a+') as f:
            f.write(_str)

    @classmethod
    def save_population_after_crossover(cls, _str, gen_no):
        file_name = './populations/crossover_%02d.txt' % (gen_no)
        with open(file_name, 'w') as f:
            f.write(_str)

    @classmethod
    def save_population_after_mutation(cls, _str, gen_no):
        file_name = './populations/mutation_%02d.txt' % (gen_no)
        with open(file_name, 'w') as f:
            f.write(_str)

    @classmethod
    def get_newest_file_based_on_prefix(cls, prefix):
        id_list = []
        file_name = './populations/begin.txt'
        f = open(file_name, 'r')
        for line in f:
            if line.startswith('indi'):
                id_list.append(int(line[9:-3]))
        if len(id_list) == 0:
            return None
        else:
            return np.max(id_list)

    @classmethod
    def load_population(cls, prefix, gen_no):
        file_name = './populations/begin.txt'
        params = StatusUpdateTool.get_init_params()
        pop = Population(params)
        f = open(file_name)
        indi_start_line = f.readline().strip()
        while indi_start_line.startswith('indi'):
            indi_no = indi_start_line[5:]
            indi = Individual(params, indi_no)
            conv_params = {}
            _str = []
            for line in f:
                line = line.rstrip('\n')
                if line.startswith('--'):
                    indi_start_line = f.readline().strip()
                    break
                else:
                    if line.startswith('Acc'):
                        # indi.acc = float(line[4:])
                        print(indi_no,line[4:])
                    elif line.startswith('def'):
                        _str.append(line)
                    elif line.startswith(' '):
                        _str.append(line)

                    else:
                        print('Unknown key for load unit type, line content:%s' % (line))
            indi.units = _str
            pop.individuals.append(indi)
        f.close()

        return pop

    @classmethod
    def read_template(cls):
        _path = './template/cifar10.py'
        part1 = []
        part2 = []
        # part3 = []

        f = open(_path)
        f.readline()  # skip this comment
        line = f.readline().rstrip()
        while line.strip() != '#generate_net':
            part1.append(line)
            line = f.readline().rstrip()
        # print('\n'.join(part1))
        # line = f.readline().rstrip()
        # while line.strip() != '#hardware':
        #     part2.append(line)
        #     line = f.readline().rstrip()

        line = f.readline().rstrip()  # skip the comment '#generate_forward'
        while line.strip() != '"""':
            part2.append(line)
            line = f.readline().rstrip()
        # print('\n'.join(part2))
        return part1, part2

    @classmethod
    def generate_pytorch_file(cls, params, indi):
        # query convolution unit
        conv_list = []


        part1, part2 = cls.read_template()
        _str = []
        current_time = time.strftime("%Y-%m-%d  %H:%M:%S")
        _str.append('"""')
        _str.append(current_time)
        _str.append('"""')
        #_str.append('%s' % (net_type))
        _str.extend(part1)
        _str.append('\n        %s' % ('#net init'))

        units_head = indi.units[:3]
        units = indi.units[3:9]
        units_tail = indi.units[-1:]

        units_num = []
        pattern = r'\(([^)]*?)\)'  # 匹配括号内的内容
        numbers = re.findall(r'\d+', re.search(pattern, units[-1]).group(1))
        numbers = list(set(map(int, numbers)))
        units_num.append(6)
        # units_num.append(0)
        units_num.extend(numbers)

        while len(numbers) > 0:
            num = re.findall(r'\d+', re.search(pattern, units[numbers[0]-1]).group(1))
            num = list(set(map(int, num)))
            units_num.extend(num)
            numbers.pop(0)
            numbers.extend(num)

        # result = []
        # for i in range(1, 7):
        #     if i in units_num:
        #         result.append(units[i - 1])
        #     else:
        #         result.append(' ')
        result = [units[i - 1] for i in sorted(set(units_num))]
        indi.units_num = [i for i in sorted(set(units_num))]

        # indi.units = units_head + result + units_tail
        _str.extend(units_head)
        _str.extend(result)
        _str.extend(units_tail)

        # _str.extend(indi.units)
        # hardware_energy = f'hardware_energy_map = {params["hardware_energy"]}\n'
        # hardware_area = f'hardware_area_map = {params["hardware_area"]}\n'
        _str.extend(part2)
        # print('\n'.join(_str))
        # _str.append('        %s' % (hardware_energy))
        #
        # _str.append('        %s' % (hardware_area))
        # _str.extend(part3)
        file_name = './scripts/%s.py' % (indi.id)
        os.makedirs('./scripts', exist_ok=True)
        script_file_handler = open(file_name, 'w')
        script_file_handler.write('\n'.join(_str))
        script_file_handler.flush()
        script_file_handler.close()

    @classmethod
    def write_to_file(cls, _str, _file):
        f = open(_file, 'w')
        f.write(_str)
        f.flush()
        f.close()


if __name__ == '__main__':
    #     pops = Utils.load_population('begin', 0)
    #     individuals = pops.individuals
    #     indi = individuals[0]
    #     u = Utils()
    #     u.generate_pytorch_file(indi)
    # _str = 'test\n test1'
    # _file = './populations/ENV_00.txt'
    # Utils.write_to_file(_str, _file)
    channel_prob_list = StatusUpdateTool.get_channel_probs()
    print(channel_prob_list)
