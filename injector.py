# -*- coding: utf-8 -*-
"""
Created on Tue Nov  5 15:57:12 2024

@author: 13355
"""

import random
import torch
import struct
from struct import pack, unpack
import numpy as np

def injector_bit_new(matrix,size,inject_type,inj_bit_pos,dtype,inj_indices=[]):

    origin_value = []
    inj_value = []
    bit_idx = 0
    for idx in inj_indices:
        idx = int(idx)
        origin_value.append(matrix[idx])
        pos = inj_bit_pos[bit_idx]
        if inject_type == "flip":
            if(dtype == "float32" ):
                value = np.array(matrix[idx], dtype=np.float32)
                value_inj =torch.from_numpy(_bitflip(value,pos)).to('cuda')
                matrix[idx] = value_inj
            elif(dtype == "float16" ):
                value = np.array(matrix[idx], dtype=np.float16)
                value_inj =torch.from_numpy(_bitflip(value,pos)).to('cuda')
                matrix[idx] = value_inj
            elif(dtype == "int32" ):
                value = np.array(matrix[idx], dtype=np.int32)
                value_inj =torch.from_numpy(_bitflip(value,pos)).to('cuda')
                matrix[idx] = value_inj
            elif(dtype == "int16"):
                value = np.array(matrix[idx], dtype=np.int16)
                value_inj = torch.from_numpy(_bitflip(value, pos)).to('cuda')
                matrix[idx] = value_inj
        elif inject_type == "zero":
            if (dtype == "float32"):
                value = np.array(matrix[idx], dtype=np.float32)
                value_inj = torch.from_numpy(_SET_zero(value, pos)).to('cuda')
                matrix[idx] = value_inj
            elif (dtype == "float16"):
                value = np.array(matrix[idx], dtype=np.float16)
                value_inj = torch.from_numpy(_SET_zero(value, pos)).to('cuda')
                matrix[idx] = value_inj
            elif (dtype == "int32"):
                value = np.array(matrix[idx], dtype=np.int32)
                value_inj = torch.from_numpy(_SET_zero(value, pos)).to('cuda')
                matrix[idx] = value_inj
            elif (dtype == "int16"):
                value = np.array(matrix[idx], dtype=np.int16)
                value_inj = torch.from_numpy(_SET_zero(value, pos)).to('cuda')
                matrix[idx] = value_inj
        elif inject_type == "one":
            if (dtype == "float32"):
                value = np.array(matrix[idx], dtype=np.float32)
                value_inj = torch.from_numpy(_SET_one(value, pos)).to('cuda')
                matrix[idx] = value_inj
            elif (dtype == "float16"):
                value = np.array(matrix[idx], dtype=np.float16)
                value_inj = torch.from_numpy(_SET_one(value, pos)).to('cuda')
                matrix[idx] = value_inj
            elif (dtype == "int32"):
                value = np.array(matrix[idx], dtype=np.int32)
                value_inj = torch.from_numpy(_SET_one(value, pos)).to('cuda')
                matrix[idx] = value_inj
            elif (dtype == "int16"):
                value = np.array(matrix[idx], dtype=np.int16)
                value_inj = torch.from_numpy(_SET_one(value, pos)).to('cuda')
                matrix[idx] = value_inj
        inj_value.append(matrix[idx])
        bit_idx = bit_idx + 1
    return origin_value,inj_value

def _bitflip(value, pos):
    """
    Implement of bitflip.
    Args:
        value (numpy.ndarray): Input data.
        pos (list): The index of flip position.

    Returns:
        numpy.ndarray, bitflip data.
    """
    bits = str(value.dtype)[-2:] if str(value.dtype)[-2].isdigit() else str(value.dtype)[-1]
    value_format = 'B' * int(int(bits) / 8)
    value_bytes = value.tobytes()
    bytes_ = list(unpack(value_format, value_bytes))
    a = len(pos)

    # 遍历 pos 列表中的每个位置，进行位翻转
    for i in range(len(pos)):
        q, r = divmod(pos[i-1], 8)
        if q < len(bytes_):  # 确保位置不超出范围
            bytes_[q] ^= 1 << r
        else:
            raise IndexError("Bit position exceeds the number of bits in the value.")

    new_value_bytes = pack(value_format, *bytes_)
    new_value = np.frombuffer(new_value_bytes, value.dtype)
    return np.array(new_value[0])

def _SET_zero(value, pos):
    """
    Implement of set one bit at zero.
    :param value: (numpy.ndarray): Input data.
    :param pos: (list): The index of flip position.
    :return:    (numpy.ndarray): bitflip data.
    """
    bits = str(value.dtype)[-2:] if str(value.dtype)[-2].isdigit() else str(value.dtype)[-1]
    value_format = 'B' * int(int(bits) / 8)
    value_bytes = value.tobytes()
    bytes_ = list(unpack(value_format, value_bytes))

    for p in pos:
        [q, r] = divmod(p, 8)
        bytes_[q] &= ~(1<<r)

    new_value_bytes = pack(value_format, *bytes_)
    new_value = np.frombuffer(new_value_bytes, value.dtype)
    return np.array(new_value[0])
def _SET_one(value, pos):
    """
    Implement of set one bit at one.
    :param value: (numpy.ndarray): Input data.
    :param pos: (list): The index of flip position.
    :return:    (numpy.ndarray): bitflip data.
    """
    bits = str(value.dtype)[-2:] if str(value.dtype)[-2].isdigit() else str(value.dtype)[-1]
    value_format = 'B' * int(int(bits) / 8)
    value_bytes = value.tobytes()
    bytes_ = list(unpack(value_format, value_bytes))

    for p in pos:
        [q, r] = divmod(p, 8)
        bytes_[q] |= 1<<r

    new_value_bytes = pack(value_format, *bytes_)
    new_value = np.frombuffer(new_value_bytes, value.dtype)
    return np.array(new_value[0])