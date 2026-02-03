"""
from __future__ import print_function
import torch
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.optim as optim
import data_loader
import os
import adder
from datetime import datetime
import multiprocessing
from utils import StatusUpdateTool
import math
from operations import OP_1, OP_2, OP_3, OP_4, OP_5, OP_6, OP_7, OP_8, OP_9, OP_10, OP_11
import numpy as np
from injector import injector_bit_new
import copy
import inspect
import re
import ast

def conv3x3(in_planes, out_planes, stride=1, cnn_type=[]):
    " 3x3 convolution with padding "
    return adder.adder2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False, cnn_type=cnn_type)

def conv1x1(in_planes, out_planes, stride=1, cnn_type=[]):
    " 1x1 convolution with padding "
    return adder.adder2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False, cnn_type=cnn_type)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, adder_type, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride=stride, cnn_type=adder_type)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes, cnn_type=adder_type)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self, block, layers, adder_type, num_classes=10):
        super(ResNet, self).__init__()
        self.inplanes = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, 16, layers[0], adder_type)
        self.layer2 = self._make_layer(block, 32, layers[1], adder_type, stride=2)
        self.layer3 = self._make_layer(block, 64, layers[2], adder_type, stride=2)
        self.avgpool = nn.AvgPool2d(8, stride=1)
        self.fc = nn.Conv2d(64 * block.expansion, num_classes, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_classes)

        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, adder_type, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                # adder.adder2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False,
                #               cnn_type=adder_type),
                conv1x1(self.inplanes, planes * block.expansion, stride=stride, cnn_type=adder_type),
                nn.BatchNorm2d(planes * block.expansion)
            )

        layers = []
        layers.append(block(inplanes=self.inplanes, planes=planes, adder_type=adder_type, stride=stride, downsample=downsample))
        self.inplanes = planes * block.expansion
        for k in range(1, blocks):
            layers.append(block(inplanes=self.inplanes, planes=planes, adder_type=adder_type))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = self.fc(x)
        x = self.bn2(x)

        return x.view(x.size(0), -1)


def resnet20(adder_type):
    return ResNet(BasicBlock, [3, 3, 3], adder_type)


def get_function_ast(func):

    source_code = inspect.getsource(func)
    tree = ast.parse(source_code)
    return tree.body[0]

def safe_eval_expression(expr):

    try:
        
        allowed_names = {"__builtins__": None}
        return eval(expr, allowed_names)
    except Exception:
        return 0  

def encode_function(func):

    var_map = {'v1': 1, 'v2': 2, 'v3': 3, 'v4': 4, 'v5': 5, 'f': 0, 'x': 6, 'w': 7}
    op_map = {'OP_1': 1, 'OP_2': 2, 'OP_3': 3, 'OP_4': 4, 'OP_5': 5, 'OP_6': 6, 'OP_7': 7, 'OP_8': 8, 'OP_9': 9, 'OP_10':10, 'OP_11':11}

    encoded = []
    actual_wx = None
    op_num = 0
    func_def = get_function_ast(func)

    
    lines, _ = inspect.getsourcelines(func)
    line_offset = func_def.lineno - 1  

    for stmt in func_def.body:
        if isinstance(stmt, ast.Assign) and stmt.targets[0].id == 'wx':
            
            wx_line = lines[stmt.lineno - line_offset - 1]
            
            expr_start = wx_line.index('=') + 1
            expr = wx_line[expr_start:].strip()
            
            actual_wx = eval(expr)
            continue

        if isinstance(stmt, ast.Assign):
            target = stmt.targets[0].id
            target_code = var_map.get(target, 99)

            if isinstance(stmt.value, ast.Call):
                func_name = stmt.value.func.id
                func_code = op_map.get(func_name, 99)

                args_code = []
                for arg in stmt.value.args:
                    if isinstance(arg, ast.Name):
                        args_code.append(var_map.get(arg.id, 99))
                    elif isinstance(arg, ast.Subscript):
                        base_code = var_map.get(arg.value.id, 99)
                        args_code.append(base_code)


                stmt_code = [target_code, func_code] + args_code
                while len(stmt_code) < 4:
                    stmt_code.append(0)

                encoded.extend(stmt_code)
                op_num += 1

    return encoded, actual_wx, op_num

#generate_net



class TrainModel(object):
    def __init__(self, device):
        data_dir = os.path.expanduser('./dataset')
        os.makedirs('./models/', exist_ok=True)
        trainloader, validate_loader = data_loader.get_train_valid_loader(data_dir)
        #testloader = data_loader.get_test_loader(data_dir, batch_size=128, shuffle=False, num_workers=0, pin_memory=False)
        self.device = device
        fc = encode_function(func)
        net = resnet20(adder_type=fc).to(device)
        # model.to(device)
        # net = nn.DataParallel(net)
        cudnn.benchmark = True
        criterion = torch.nn.CrossEntropyLoss().cuda(device=device)
        optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=400)

        self.layers_inject = ['layer1.0.conv1.adder', 'layer1.0.conv2.adder',
                         'layer1.1.conv1.adder', 'layer1.1.conv2.adder', 'layer1.2.conv1.adder', 'layer1.2.conv2.adder',
                         'layer2.0.conv1.adder', 'layer2.0.conv2.adder', 'layer2.0.downsample.0.adder', 'layer2.1.conv1.adder',
                         'layer2.1.conv2.adder', 'layer2.2.conv1.adder', 'layer2.2.conv2.adder',
                         'layer3.0.conv1.adder', 'layer3.0.conv2.adder', 'layer3.0.downsample.0.adder', 'layer3.1.conv1.adder',
                         'layer3.1.conv2.adder', 'layer3.2.conv1.adder', 'layer3.2.conv2.adder']
        self.base_model = None
        best_acc = 0.0
        self.criterion = criterion
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

        self.best_acc = best_acc
        self.all_accuracies = []
        self.trainloader = trainloader
        self.validate_loader = validate_loader
        self.file_id = os.path.basename(__file__).split('.')[0]

        self.net = net

        self.layer_param_counts = {}
        self.val = []
        self.reliability = 0
        self.correct_acc = 0

    def log_record(self, _str, first_time=False):
        dt = datetime.now()
        dt.strftime( '%Y-%m-%d %H:%M:%S' )
        if first_time:
            file_mode = 'w'
        else:
            file_mode = 'a+'
        f = open('./log/%s.txt'%(self.file_id), file_mode)
        f.write('[%s]-%s\n'%(dt, _str))
        f.flush()
        f.close()

    def quant(self):
        Q=16
        Max_A=2**(Q-1)-1
        Max_B=-1*2**(Q-1)
        self.base_model = copy.deepcopy(self.net)
        for name in self.base_model.state_dict().keys():
            if name in self.layers_inject:
                w_tensor = self.base_model.state_dict()[name]

                w = torch.quantile(torch.abs(w_tensor).flatten(), 0.98)
                delta = w / (2 ** (Q - 1) - 1)
                wq = torch.round(w_tensor/delta)
                wq_clamp = torch.clamp(wq, max=Max_A, min=Max_B)
                self.base_model.state_dict()[name] = wq_clamp
                self.val.append(delta)


    def unquant(self, model):
        i = 0
        for name in model.state_dict().keys():
            if name in self.layers_inject:
                w_tensor = model.state_dict()[name]
                #print(name)
                wq_clamp = w_tensor * self.val[i]
                model.state_dict()[name] = wq_clamp
                i += 1
        return model

    def inject_errors_across_all_layers(self, inject_type="flip", dtype="int16", num_runs=5, bit_type_int=16):

        inj_bit_pos = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
        state_dict = self.base_model.state_dict()
        layer_param_counts = {}

        for layer_name in self.layers_inject:
            
            for key in state_dict:
                if layer_name in key:
                    param_tensor = state_dict[key]
                    num_params = param_tensor.numel()  
                    layer_param_counts[layer_name] = num_params
                    break  



        failure_rate = 0.005
        # for failure_rate in failure_rates:
        all_accuracies = []
        for run in range(num_runs):
            model = copy.deepcopy(self.base_model)
            for layer_name, size in layer_param_counts.items():

                weight_tensor = model.state_dict()[layer_name]
                matrix_storage = weight_tensor.storage()


                inj_indices_all = np.random.choice(size, max(0, round(size * failure_rate)), replace=False)


                selected_indices = inj_indices_all

                inj_indices = np.array(selected_indices)


                inj_bit_pos_new = [np.random.choice(inj_bit_pos) for _ in inj_indices]
                processed_inj_bit_pos_new = [
                    list(range(15, bit_type_int - 2, -1)) if item == bit_type_int - 1 else [item]
                    for item in inj_bit_pos_new
                ]

                origin_value, inj_value = injector_bit_new(
                    matrix=matrix_storage,
                    size=size,
                    inject_type=inject_type,
                    inj_bit_pos=processed_inj_bit_pos_new,
                    dtype=dtype,
                    inj_indices=inj_indices
                )

            model = self.unquant(model)
            self.net = model
            self.test()
            all_accuracies.append(self.correct_acc)
        mean_acc = np.mean(all_accuracies)
        results = mean_acc
        self.reliability = results/self.best_acc

        # return results

    def train(self, epoch):
        total = 0
        correct = 0
        self.net.train()
        train_loss_list = []
        train_acc = []
        for i, (images, labels) in enumerate(self.trainloader):
            #images, labels = Variable(images).cuda(device=GPU_ID), Variable(labels).cuda(device=GPU_ID)
            images = images.to(self.device)  
            labels = labels.to(self.device) 
            # if images.size(0) % 12 != 0:
            #     break
            self.optimizer.zero_grad()
            output = self.net(images)
            train_loss = self.criterion(output, labels)
            train_loss.backward()
            self.optimizer.step()

            train_loss_list.append(train_loss.data.item())
            _, predicted = torch.max(output.data, 1)
            total += labels.size(0)
            correct += (predicted == labels.data).sum()
        self.lr_scheduler.step()
        train_loss = np.mean(train_loss_list)
        train_acc = correct/total
        self.all_accuracies.append(train_acc.cpu())
        self.log_record('Train-Epoch:%3d,  Loss: %.3f, Acc:%.3f'% (epoch+1, train_loss, train_acc))

    def test(self):
        self.net.eval()
        total_correct = 0
        test_loss = 0.0
        total_img = 0
        with torch.no_grad():
            for i, (images, labels) in enumerate(self.validate_loader):
                images, labels = Variable(images).cuda(), Variable(labels).cuda()
                total_img += images.size(0)
                output = self.net(images)
                test_loss += self.criterion(output, labels).sum()
                pred = output.data.max(1)[1]
                total_correct += pred.eq(labels.data.view_as(pred)).sum()
        test_loss /= total_img
        self.correct_acc = float(total_correct) / total_img
        # self.all_accuracies.append(self.correct_acc)
        if self.correct_acc > self.best_acc:
            self.best_acc = self.correct_acc
            # torch.save(self.net.state_dict(), './models/'+self.file_id)
        self.log_record('Validate-Loss:%.3f, Acc:%.3f'%(test_loss, self.correct_acc))

    def process(self):
        epoch1 = 50
        epoch2 = 200
        hurdles_acc1 = 0.65
        hurdles_acc2 = 0.75

        self.log_record('Train epoch from %d to %d' % (0, epoch1))
        for p in range(epoch1):
            self.train(p)
            self.test()
            if p >= 15:
                mean_acc = np.mean(self.all_accuracies)
                std_dev = np.std(self.all_accuracies)
                cv = std_dev / mean_acc if mean_acc != 0 else float('inf')
                if cv <= 0.05:
                    print(f"CV threshold met at run {p}. Stopping early.")
                    self.log_record(f"CV threshold met at run {p}. Stopping early.")
                    break
        if self.best_acc > hurdles_acc1:
            self.log_record('Train epoch from %d to %d' % (epoch1, epoch2))
            for p in range(epoch1, epoch2):
                self.train(p)
                self.test()
        if self.best_acc > hurdles_acc2:
            self.log_record('Train epoch from %d to %d' % (epoch2, 400))
            for p in range(epoch2, 400):
                self.train(p)
                self.test()


        self.quant()
        self.inject_errors_across_all_layers()

        return self.best_acc, self.reliability


class RunModel(object):
    def do_work(self, gpu_id, file_id, inherit=None, _type=-1):
        torch.cuda.set_device(int(gpu_id))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        best_acc = 0.0
        reliability = 0
        hardware_energy = 0

        hardware_energy_map = [0.0546, 0.0709, 0.0097, 0.0412, 0.0366, 0.0, 0.0090, 0.0, 0.0088, 0.0006, 0.0006]

        m = TrainModel(device=device)
        try:

            m.log_record('Used GPU#%s, worker name:%s[%d]'%(gpu_id, multiprocessing.current_process().name, os.getpid()), first_time=True)


            info = m.process()
            best_acc, reliability = info
            hardware_str = inspect.getsource(func)
            hardware_num = re.findall(r'OP_(\d+)', hardware_str)
            hardware_num = list(map(int, hardware_num))

            for num in hardware_num:
                hardware_energy += hardware_energy_map[num - 1]

            # import random
            # best_acc = random.random()
            # reliability = random.random()
            # hardware_energy = random.random()

        except BaseException as e:
            print('Exception occurs, file:%s, pid:%d...%s'%(file_id, os.getpid(), str(e)))
            m.log_record('Exception occur:%s'%(str(e)))
        finally:
            m.log_record('Finished-Acc:%.3f'%best_acc)

            path = f'./populations/after{file_id}.txt'
            f = open(path, 'a+')
            f.write('%s: Acc=%.5f, Reliability=%.5f, Hardware_energy=%f\n'%(file_id, best_acc, reliability, hardware_energy))
            f.flush()
            f.close()
"""


