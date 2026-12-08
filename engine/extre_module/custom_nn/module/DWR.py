'''  
本文件由BiliBili：魔傀面具整理     
engine/extre_module/module_images/DWR.png
论文链接：https://arxiv.org/pdf/2212.01173
'''

import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../../../..') 
  
import warnings
warnings.filterwarnings('ignore')
from calflops import calculate_flops     

import torch  
import torch.nn as nn

from engine.extre_module.ultralytics_nn.conv import Conv
     
class DWR(nn.Module):
    def __init__(self, inc, ouc) -> None:
        super().__init__() 

        if inc != ouc:  
            self.conv1x1 = Conv(inc, ouc, 1)
        else:
            self.conv1x1 = nn.Identity()

        self.conv_3x3 = Conv(ouc, ouc // 2, 3)
    
        self.conv_3x3_d1 = Conv(ouc // 2, ouc, 3, d=1)    
        self.conv_3x3_d3 = Conv(ouc // 2, ouc // 2, 3, d=3)
        self.conv_3x3_d5 = Conv(ouc // 2, ouc // 2, 3, d=5)  
  
        self.conv_1x1 = Conv(ouc * 2, ouc, k=1) 
    
    def forward(self, x):
        x = self.conv1x1(x)
        conv_3x3 = self.conv_3x3(x)    
        x1, x2, x3 = self.conv_3x3_d1(conv_3x3), self.conv_3x3_d3(conv_3x3), self.conv_3x3_d5(conv_3x3) 
        x_out = torch.cat([x1, x2, x3], dim=1)
        x_out = self.conv_1x1(x_out) + x     
        return x_out


class ADWR(nn.Module):
    def __init__(self, inc, ouc) -> None:
        super().__init__()

        if inc != ouc:
            self.conv1x1 = Conv(inc, ouc, 1)
        else:
            self.conv1x1 = nn.Identity()

        # 原 DWR 主干
        self.conv_3x3 = Conv(ouc, ouc // 2, 3)

        self.conv_3x3_d1 = Conv(ouc // 2, ouc, 3, d=1)
        self.conv_3x3_d3 = Conv(ouc // 2, ouc // 2, 3, d=3)
        self.conv_3x3_d5 = Conv(ouc // 2, ouc // 2, 3, d=5)

        self.conv_1x1 = Conv(ouc * 2, ouc, k=1)

        # =====================================================
        # Adaptive branch weighting
        # =====================================================
        hidden = max(ouc // 16, 8)

        self.branch_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ouc, hidden, kernel_size=1, bias=True),
            nn.SiLU(),
            nn.Conv2d(hidden, 3, kernel_size=1, bias=True)
        )

        # 最后一层初始化为0
        # softmax后初始为 [1/3, 1/3, 1/3]
        # 再乘3 => [1, 1, 1]
        # 因此初始状态基本等价于原始DWR
        nn.init.zeros_(self.branch_gate[-1].weight)
        nn.init.zeros_(self.branch_gate[-1].bias)

    def forward(self, x):
        x = self.conv1x1(x)

        conv_3x3 = self.conv_3x3(x)

        x1 = self.conv_3x3_d1(conv_3x3)
        x2 = self.conv_3x3_d3(conv_3x3)
        x3 = self.conv_3x3_d5(conv_3x3)

        # 每张图动态生成三个分支权重
        weights = self.branch_gate(x)
        weights = torch.softmax(weights, dim=1) * 3.0

        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]
        w3 = weights[:, 2:3]

        x1 = x1 * w1
        x2 = x2 * w2
        x3 = x3 * w3

        x_out = torch.cat([x1, x2, x3], dim=1)
        x_out = self.conv_1x1(x_out) + x

        return x_out


    

if __name__ == '__main__':
    RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    batch_size, in_channel, out_channel, height, width = 1, 16, 32, 32, 32
    inputs = torch.randn((batch_size, in_channel, height, width)).to(device) 

    module = DWR(in_channel, out_channel).to(device)
    
    outputs = module(inputs)
    print(GREEN + f'inputs.size:{inputs.size()} outputs.size:{outputs.size()}' + RESET)

    print(ORANGE)
    flops, macs, _ = calculate_flops(model=module,     
                                     input_shape=(batch_size, in_channel, height, width), 
                                     output_as_string=True,     
                                     output_precision=4, 
                                     print_detailed=True)   
    print(RESET)