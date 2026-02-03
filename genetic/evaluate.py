from utils import Utils, GPUTools, StatusUpdateTool
import importlib
from multiprocessing import Process
import time, os, sys
from asyncio.tasks import sleep
import re

class FitnessEvaluate(object):

    def __init__(self, params, individuals, log):
        self.individuals = individuals
        self.log = log
        self.params = params

    def generate_to_python_file(self):
        self.log.info('Begin to generate python files')
        for indi in self.individuals:
            Utils.generate_pytorch_file(self.params, indi)
        self.log.info('Finish the generation of python files')

    def evaluate(self):
        """
        load fitness from cache file
        """
        self.log.info('Query fitness from cache')
        _map = Utils.load_cache_data()
        _count = 0
        for indi in self.individuals:
            _key, _str = indi.uuid()
            if _key in _map:
                _count += 1
                _acc = _map[_key][0]
                _reliability = _map[_key][1]
                _hardware_energy = _map[_key][2]
                self.log.info('Hit the cache for %s, key:%s, acc:%.5f, assigned_acc:%.5f'%(indi.id, _key, float(_acc), indi.acc))
                indi.acc = _acc
                indi.reliability = _reliability
                indi.hardware_energy = _hardware_energy
                indi.set_cost()
        self.log.info('Total hit %d individuals for fitness'%(_count))

        has_evaluated_offspring = False
        for indi in self.individuals:
            if indi.acc < 0:
                has_evaluated_offspring = True
                time.sleep(6) #60
                gpu_id = GPUTools.detect_available_gpu_id()
                while gpu_id is None:
                    time.sleep(300) #300
                    gpu_id = GPUTools.detect_available_gpu_id()
                if gpu_id is not None:
                    file_name = indi.id
                    inherit_id = indi.inherit_id
                    self.log.info('Begin to train %s'%(file_name))
                    module_name = 'scripts.%s'%(file_name)
                    if module_name in sys.modules.keys():
                        self.log.info('Module:%s has been loaded, delete it'%(module_name))
                        del sys.modules[module_name] 
                        _module = importlib.import_module('.', module_name)
                    else:
                        _module = importlib.import_module('.', module_name)
                    _class = getattr(_module, 'RunModel')
                    cls_obj = _class()
                    p=Process(target=cls_obj.do_work, args=('%d'%(gpu_id), file_name, inherit_id, indi.acc))
                    p.start()
            else:
                file_name = indi.id
                self.log.info('%s has inherited the fitness as %.5f, no need to evaluate'%(file_name, indi.acc))
                f = open(f'./populations/after{indi.id}.txt', 'a+')
                f.write('%s: Acc=%.5f, Reliability=%.5f, Hardware_energy=%f\n'%(file_name, indi.acc, indi.reliability, indi.hardware_energy))
                f.flush()
                f.close()


        if has_evaluated_offspring:
            all_finished = False
            while all_finished is not True:
                time.sleep(100)
                all_finished = GPUTools.all_gpu_available()


        if has_evaluated_offspring:
            for indi in self.individuals:
                if indi.acc < 0:
                    file_name = f'./populations/after{indi.id}.txt'
                    while os.path.exists(file_name) != True:
                        self.log.warn(
                            'Waiting for individuals %s to complete evaluate' % (indi.id))
                        time.sleep(120)
                    assert os.path.exists(file_name) == True
                    f = open(file_name, 'r')
                    fitness_map = {}
                    for line in f:
                        match = re.search(
                            r"(indi\d+-\d+): Acc=(\d+\.\d+), Reliability=(\d+\.\d+), Hardware_energy=(\d+\.\d+)",
                            line)
                        if match:
                            # 如果匹配成功，提取结果
                            indi_id = match.group(1)  # 提取 indi0012 中的数字部分
                            acc = float(match.group(2))  # 提取 Acc 的值并转换为浮点数
                            reliability = float(match.group(3))  # 提取 reliability 的值并转换为浮点数
                            hardware_energy = float(match.group(4))
                            fitness_map[indi_id] = [acc, reliability, hardware_energy]
                    f.close()

                    while indi.id not in fitness_map:
                        self.log.warn('The individuals have been evaluated, but the records are not correct, the fitness of %s does not exist in %s, wait 120 seconds'%(indi.id, file_name))
                        sleep(120) 
                    indi.acc = fitness_map[indi.id][0]
                    indi.reliability = fitness_map[indi.id][1]
                    indi.hardware_energy = fitness_map[indi.id][2]

                    indi.set_cost()
        else:
            self.log.info('None offspring has been evaluated')

        Utils.save_fitness_to_cache(self.individuals)







