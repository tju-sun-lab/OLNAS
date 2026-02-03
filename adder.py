'''
Copyright (C) 2020. Huawei Technologies Co., Ltd. All rights reserved.
This program is free software; you can redistribute it and/or modify
it under the terms of BSD 3-Clause License.
This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
BSD 3-Clause License for more details.
'''
import torch
import torch.nn as nn
import numpy as np
from torch.autograd import Function
import math
import operator_cuda
import ast
import inspect
# import adder_cuda

# def get_function_ast(func):
#     """获取函数的抽象语法树"""
#     source_code = inspect.getsource(func)
#     tree = ast.parse(source_code)
#     return tree.body[0]

# def safe_eval_expression(expr):
#     """安全地计算简单表达式的值"""
#     try:
#         # 只允许基本的数学运算和数字
#         allowed_names = {"__builtins__": None}
#         return eval(expr, allowed_names)
#     except Exception:
#         return 0  # 计算失败时返回默认值

# def encode_function(func):
#     """动态编码任意函数并提取实际的wx值"""
#     var_map = {'v1': 1, 'v2': 2, 'v3': 3, 'v4': 4, 'v5': 5, 'f': 0, 'x': 6, 'w': 7}
#     op_map = {'OP_1': 1, 'OP_2': 2, 'OP_3': 3, 'OP_4': 4, 'OP_5': 5, 'OP_6': 6, 'OP_7': 7, 'OP_8': 8, 'OP_9': 9, 'OP_10':10, 'OP_11':11}
    
#     encoded = []
#     actual_wx = None
#     op_num = 0
#     func_def = get_function_ast(func)
    
#     # 提取函数源代码的行
#     lines, _ = inspect.getsourcelines(func)
#     line_offset = func_def.lineno - 1  # 函数定义的行偏移
    
#     for stmt in func_def.body:
#         if isinstance(stmt, ast.Assign) and stmt.targets[0].id == 'wx':
#             # 提取wx赋值行的源代码
#             wx_line = lines[stmt.lineno - line_offset - 1]
#             # 提取等号右边的部分
#             expr_start = wx_line.index('=') + 1
#             expr = wx_line[expr_start:].strip()
#             # 计算表达式的值
#             actual_wx = eval(expr)
#             continue
        
#         # 处理其他赋值语句和函数调用
#         if isinstance(stmt, ast.Assign):
#             target = stmt.targets[0].id
#             target_code = var_map.get(target, 99)
            
#             if isinstance(stmt.value, ast.Call):
#                 func_name = stmt.value.func.id
#                 func_code = op_map.get(func_name, 99)
                
#                 args_code = []
#                 for arg in stmt.value.args:
#                     if isinstance(arg, ast.Name):
#                         args_code.append(var_map.get(arg.id, 99))
#                     elif isinstance(arg, ast.Subscript):
#                         base_code = var_map.get(arg.value.id, 99)
#                         args_code.append(base_code)
                
#                 # 构建当前语句的编码，不足4个时补0
#                 stmt_code = [target_code, func_code] + args_code
#                 while len(stmt_code) < 4:
#                     stmt_code.append(0)
                
#                 encoded.extend(stmt_code)
#                 op_num += 1
    
#     return encoded, actual_wx, op_num

def adder2d_function(X, W, stride=1, padding=0, cnn_type=[]):
    n_filters, d_filter, h_filter, w_filter = W.size()
    n_x, d_x, h_x, w_x = X.size()

    h_out = (h_x - h_filter + 2 * padding) / stride + 1
    w_out = (w_x - w_filter + 2 * padding) / stride + 1

    h_out, w_out = int(h_out), int(w_out)

    X_col = torch.nn.functional.unfold(X.view(1, -1, h_x, w_x), h_filter, dilation=1, padding=padding,
                                       stride=stride).view(n_x, -1, h_out * w_out)
    X_col = X_col.permute(1, 2, 0).contiguous().view(X_col.size(1), -1)
    W_col = W.view(n_filters, -1)

    out = adder_0.apply(W_col, X_col, cnn_type)
    # out = adder_4.apply(W_col, X_col)
    out = out.view(n_filters, h_out, w_out, n_x)
    out = out.permute(3, 0, 1, 2).contiguous()

    return out


class adder_0(Function):
    @staticmethod
    def forward(ctx, W_col, X_col, func):
        ctx.save_for_backward(W_col, X_col)

        encoded_result, wx, op_num = func
        adder_ty = torch.tensor(encoded_result, dtype=torch.int32, device=W_col.device)
        output = torch.randn((W_col.size(0),X_col.size(1)), device=W_col.device)
        operator_cuda.OP_CONV(X_col, W_col, output, adder_ty, op_num)

        ctx.wx = wx

        return output

    @staticmethod
    def backward(ctx, grad_output):
        W_col, X_col = ctx.saved_tensors

        if ctx.wx == 1:
            fd = [1, 0, 0, 1]
        elif ctx.wx == 2:
            fd = [1, -1, -1, 1]
        elif ctx.wx == 3:
            fd = [-1, -1, -1, -1]
        adder_ty = torch.tensor(fd, dtype=torch.int32, device=W_col.device)
        grad_W_col = torch.zeros_like(W_col, device=W_col.device)
        grad_X_col = torch.zeros_like(X_col, device=X_col.device)
        operator_cuda.OP_BACKWARD(grad_output.contiguous(), X_col, W_col, grad_W_col, grad_X_col, adder_ty)
        grad_W_col = grad_W_col / grad_W_col.norm(p=2).clamp(min=1e-12) * math.sqrt(W_col.size(1) * W_col.size(0)) / 4

        return grad_W_col, grad_X_col, None



class adder2d(nn.Module):

    def __init__(self, input_channel, output_channel, kernel_size, stride=1, padding=0, bias=False, cnn_type=[]):
        super(adder2d, self).__init__()
        self.stride = stride
        self.padding = padding
        self.cnn_type = cnn_type
        self.input_channel = input_channel
        self.output_channel = output_channel
        self.kernel_size = kernel_size
        self.adder = torch.nn.Parameter(
            nn.init.normal_(torch.randn(output_channel, input_channel, kernel_size, kernel_size)))
        self.bias = bias
        if bias:
            self.b = torch.nn.Parameter(nn.init.uniform_(torch.zeros(output_channel)))

    def forward(self, x):
        output = adder2d_function(x, self.adder, self.stride, self.padding, self.cnn_type)
        if self.bias:
            output += self.b.unsqueeze(0).unsqueeze(2).unsqueeze(3)

        return output
