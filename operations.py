import torch
import torch.nn as nn
import numpy as np
from torch.autograd import Function
import math

def OP_1(x, w):

    return x+w

def OP_2(x, w):

    return x-w

def OP_3(x, w):

    return torch.sign(x)*w


def OP_4(x, w):

    return torch.min(x,w)


def OP_5(x, w):

    return torch.max(x,w)


def OP_6(x):
    return torch.sign(x)

def OP_7(x):
    return torch.abs(x)

def OP_8(x):
    return x

def OP_9(x):
    return -x

def OP_10(x):

    return torch.where(x <= 0, torch.tensor(0.0), x)

def OP_11(x):

    return torch.where(x >= 0, torch.tensor(0.0), x)