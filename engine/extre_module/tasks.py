import os, sys, re, yaml, contextlib  
from pathlib import Path  
from functools import partial   
from ..core import register     
from ..misc.dist_utils import Multiprocess_sync, is_dist_available_and_initialized
from ..backbone.common import FrozenBatchNorm2d   

import timm
import torch     
import torch.nn as nn
   
from engine.logger_module import get_logger

from engine.backbone.hgnetv2 import StemBlock, HG_Stage
from engine.backbone.dinov3 import ConvNeXt_Tiny, ConvNeXt_Small, ConvNeXt_Base, ConvNeXt_Large    
from engine.backbone.hgnetv2_GQL import HG_Stage_MSBlock 
from engine.deim.hybrid_encoder import RepNCSPELAN4, ConvNormLayer_fuse, SCDown, CSPLayer, TransformerEncoderBlock  
from engine.deim.dfine_decoder import DFINETransformer
from engine.deim.dq_dfine_decoder import DQDFINETransformer

from engine.extre_module.ultralytics_nn.conv import Concat, Add, Conv
from engine.extre_module.ultralytics_nn.block import Bottleneck, C3_Block, C2f_Block, C3k2_Block, MetaFormer_Block, MetaFormer_Mona, \
                            MetaFormer_SEFN, MetaFormer_Mona_SEFN, NCHW2NLC2NCHW, GetIndexOutput, GetRGBModalityTensor, GetNPYModalityTensor    
     
from engine.extre_module.custom_nn.attention.CDFA import ContrastDrivenFeatureAggregation
from engine.extre_module.custom_nn.attention.GQL import GQL, GQL_Weight  
from engine.extre_module.custom_nn.conv_module.psconv import PSConv     
from engine.extre_module.custom_nn.module.IDWB import InceptionDWBlock  
from engine.extre_module.custom_nn.block.RepHMS import RepHMS    
from engine.extre_module.custom_nn.block.MANet import MANet
from engine.extre_module.custom_nn.module.MSBlock import MSBlock_GQL
from engine.extre_module.custom_nn.neck_module.HyperCompute import HyperComputeModule   
from engine.extre_module.custom_nn.transformer.DAttention import DAttention
from engine.extre_module.custom_nn.transformer.AdaptiveSparseSA import AdaptiveSparseSA     
from engine.extre_module.custom_nn.transformer.PolaLinearAttention import PolaLinearAttention
from engine.extre_module.custom_nn.neck_module.HyperACE import HyperACE, FullPAD_Tunnel, DownsampleConv   
from engine.extre_module.custom_nn.neck_module.GoldYOLO import *    
from engine.extre_module.custom_nn.neck_module.HS_FPN import *
from engine.extre_module.custom_nn.neck_module.ASF import Zoom_cat, ScalSeq, asf_attention_model
from engine.extre_module.custom_nn.neck_module.CTrans import ChannelTransformer
from engine.extre_module.custom_nn.featurefusion.CIDAF import CIDAF  
from engine.extre_module.custom_nn.featurefusion.WDAF import WDAF    
from engine.extre_module.custom_nn.downsample.FreqLAWDS import FreqLAWDS     
from engine.extre_module.custom_nn.downsample.RouterLAWDS import RouterLAWDS
from engine.extre_module.custom_nn.downsample.EdgeLAWDS import EdgeLAWDS
from engine.extre_module.custom_nn.featurefusion.mfm import MFM   
from engine.extre_module.custom_nn.featurefusion.mpca import MultiScalePCA, MultiScalePCA_Down    
from engine.extre_module.custom_nn.neck.FDPN import FocusFeature, DynamicFrequencyFocusFeature, AlignmentGuidedFocusFeature, ADown
from engine.extre_module.custom_nn.mlp.ConvolutionalGLU import ConvolutionalGLU
from engine.extre_module.custom_nn.module.nnWNet import *   
from engine.extre_module.custom_nn.module.ARF import ARF
from engine.extre_module.custom_nn.module.LWGA import LWGA
from engine.extre_module.custom_nn.moe.moe_module import ESMoE     

#rf
from engine.extre_module.custom_nn.transformer.biformer import BiLevelRoutingAttention_nchw
from engine.extre_module.custom_nn.attention.ACA import ACA
from engine.extre_module.custom_nn.transformer.LRSA import LRSA
from engine.extre_module.custom_nn.downsample.SPDConv import SPDConv
from engine.extre_module.custom_nn.upsample.DySample import DySample
from engine.extre_module.custom_nn.attention.lsk import LSKBlock
from engine.extre_module.custom_nn.attention.ca import CoordAtt
from engine.extre_module.custom_nn.conv_module.dynamic_snake_conv import DySnakeConv
from engine.extre_module.custom_nn.downsample.WaveletPool import WaveletPool
from engine.extre_module.custom_nn.conv_module.dbb import DiverseBranchBlock
from engine.extre_module.custom_nn.downsample.ADown import ADown
from engine.extre_module.custom_nn.module.fasterblock import Faster_Block
from engine.extre_module.custom_nn.attention.simam import SimAM
from engine.extre_module.custom_nn.module.DWR import DWR,ADWR
from engine.extre_module.custom_nn.attention.DeformableLKA import DeformableLKA
from engine.extre_module.custom_nn.module.starblock import Star_Block
from engine.extre_module.custom_nn.module.UniRepLKBlock import UniRepLKNetBlock
from engine.extre_module.custom_nn.module.mambaout import MambaOut
from engine.extre_module.custom_nn.featurefusion.FAAFusion import FAAFusion
from engine.extre_module.custom_nn.neck_module.ASF import asf_attention_model
from engine.extre_module.custom_nn.conv_module.wtconv2d import WTConv2d
from engine.extre_module.custom_nn.conv_module.pconv import Partial_Conv
from engine.extre_module.custom_nn.module.MSBlock import MSBlock
from engine.extre_module.custom_nn.module.EBlock import EBlock
from engine.extre_module.custom_nn.block.rgcspelan import RGCSPELAN
from engine.extre_module.custom_nn.module.PKIBlock import PKIBlock
from engine.extre_module.custom_nn.conv_module.DilatedReparamConv import DilatedReparamConv
from engine.extre_module.custom_nn.conv_module.ScConv import ScConv
from engine.extre_module.custom_nn.downsample.HWD import HWD
from engine.extre_module.custom_nn.module.RepViTBlock import RepViTBlock
from engine.extre_module.custom_nn.conv_module.DynamicConv import DynamicConv
from engine.extre_module.custom_nn.conv_module.Converse2D import Converse2D
from engine.extre_module.custom_nn.conv_module.SFSConv import SFS_Conv
from engine.extre_module.custom_nn.module.StripBlock import StripBlock
from engine.extre_module.custom_nn.conv_module.RMBC import RepMBConv
from engine.extre_module.custom_nn.conv_module.FourierConv import FourierConv
from engine.extre_module.custom_nn.downsample.DRFD import DRFD
from engine.extre_module.custom_nn.conv_module.FDConv import FDConv
from engine.extre_module.custom_nn.module.iRMB import iRMB
from engine.extre_module.custom_nn.module.MSCB import MSCB
from engine.extre_module.custom_nn.featurefusion.GDSAFusion import GDSAFusion
from engine.extre_module.custom_nn.conv_module.IDWC import InceptionDWConv2d
from engine.extre_module.custom_nn.block.RepHMS import RepHMS
from engine.extre_module.custom_nn.neck_module.HyperACE import HyperACE
from engine.extre_module.custom_nn.stem.RepStem import RepStem
from engine.extre_module.custom_nn.conv_module.psconv import PSConv
from engine.extre_module.custom_nn.featurefusion.DPCF import DPCF
from engine.extre_module.custom_nn.featurefusion.mfm import MFM
from engine.extre_module.custom_nn.featurefusion.PST import PST
from engine.extre_module.custom_nn.neck_module.HS_FPN import HFP, SDP
from engine.extre_module.custom_nn.featurefusion.CSFCN import SFC_G2
from engine.extre_module.custom_nn.transformer.DAttention import DAttentionBlock
from engine.extre_module.custom_nn.featurepreprocess.FAENet import FAENetBlock







RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"   
logger = get_logger(__name__)   
 
__all__ = ['DEIM_MG']

@register(force=True) # 避免因为导入导致的多次注册
class DEIM_MG(nn.Module): 
    __share__ = ['num_classes', 'eval_spatial_size']
    def __init__(self, \
        yaml_path, 
        pretrained=None,     
        freeze_stem_only=False,
        freeze_at=-1,
        freeze_norm=False,
        num_classes=80,   
        eval_spatial_size=(640, 640), 
        temporal_fusion=None,          # None / 'mean' / 'cosine'
        temporal_layers=(2, 3)
    ):
        super().__init__()
        d = yaml_load(yaml_path)     
        backbone, encoder, decoder, self.save = parse_model(d, ch=3, nc=num_classes, eval_spatial_size=eval_spatial_size, verbose=True)  
        self.backbone = backbone
        self.encoder = encoder
        self.decoder = decoder     
        
        # ---- 时序聚合 ----
        self.temporal = None
        self.temporal_layers = tuple(temporal_layers)
    
        # print(self.backbone.state_dict().keys())

        if freeze_at >= 0:
            self._freeze_parameters(self.backbone[0])     
            if not freeze_stem_only:   
                for i in range(min(freeze_at + 1, len(self.stages))):
                    self._freeze_parameters(self.stages[i + 1]) 

        if freeze_norm:     
            self._freeze_norm(self.backbone) 

        if pretrained:
            RED, GREEN, RESET = "\033[91m", "\033[92m", "\033[0m"    
            try:   
                state = torch.load(pretrained, map_location='cpu')     
                logger.info(f"Loaded stage1 {pretrained} HGNetV2 from local file.")     

                # need_keep_key_prefix_list = ['0.*', '1.*']   
                # need_pop_key_list = []
                # for key in state.keys():  
                #     need_pop = True
                #     for keep in need_keep_key_prefix_list:
                #         if re.match(keep, key):
                #             need_pop = False
                #             break
                #     if need_pop:     
                #         need_pop_key_list.append(key)     
                # for key in need_pop_key_list:    
                #     state.pop(key)    
                
                logger.info(RED + f'Loading Pretrained State Dict Key Names:{state.keys()}' + RESET)
    
                self.backbone.load_state_dict(state, strict=False)   
    
            except (Exception, KeyboardInterrupt) as e:
                if (is_dist_available_and_initialized() and torch.distributed.get_rank() == 0) or (not is_dist_available_and_initialized()):
                    logger.error(f"Loading Backbone Pretrained Weight Error. Message:{str(e)}")
                exit()
    
    # def forward(self, x, targets=None):
    #     y = []
    #     for idx, m in enumerate(list(self.backbone.children()) + list(self.encoder.children())):
    #         # print(idx, m.f, m.i)    
    #         if m.f != -1:  # if not from previous layer
    #             x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
    #         x = m(x)  # run
    #         y.append(x if m.i in self.save else None)  # save output
     
    #     x = self.decoder([y[j] for j in self.decoder.f], targets)   
    #     return x  




    def _run_backbone(self, x, y=None):
        """只跑 backbone 那一段，返回 (最后输出, y 列表)。"""
        y = [] if y is None else y
        for m in self.backbone.children():
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        return x, y

    def forward(self, x, targets=None):
        # 时序模式下 dataloader 给的是 dict
        if isinstance(x, dict):
            x_cur, x_prev = x['rgb'], x.get('prev', None)
        else:
            x_cur, x_prev = x, None

        x, y = self._run_backbone(x_cur)

        if x_prev is not None and self.temporal is not None:
            _, y_prev = self._run_backbone(x_prev)      # 权重共享，同一个 backbone
            for k in self.temporal_layers:
                y[k] = self.temporal[str(k)](y[k], y_prev[k])

        # encoder 照原样，一行没改
        for m in self.encoder.children():
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)

        x = self.decoder([y[j] for j in self.decoder.f], targets)
        return x








     
    def deploy(self, ):
        self.eval()    
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):   
                m.convert_to_deploy()  
        return self  
    
    def _freeze_norm(self, m: nn.Module):
        if isinstance(m, nn.BatchNorm2d):
            m = FrozenBatchNorm2d(m.num_features)
        else:
            for name, child in m.named_children():
                _child = self._freeze_norm(child)   
                if _child is not child: 
                    setattr(m, name, _child)
        return m   
 
    def _freeze_parameters(self, m: nn.Module):    
        for p in m.parameters():     
            p.requires_grad = False

def yaml_load(file="data.yaml", append_filename=False):
    """     
    Load YAML data from a file.

    Args:  
        file (str, optional): File name. Default is 'data.yaml'.  
        append_filename (bool): Add the YAML filename to the YAML dictionary. Default is False.     
     
    Returns:  
        (dict): YAML data and file name.
    """
    assert Path(file).suffix in {".yaml", ".yml"}, f"Attempting to load non-YAML file {file} with yaml_load()"
    with open(file, errors="ignore", encoding="utf-8") as f:    
        s = f.read()  # string
     
        # Remove special characters
        if not s.isprintable():
            s = re.sub(r"[^\x09\x0A\x0D\x20-\x7E\x85\xA0-\uD7FF\uE000-\uFFFD\U00010000-\U0010ffff]+", "", s)  
   
        # Add YAML filename to dict and return    
        data = yaml.safe_load(s) or {}  # always return a dict (yaml.safe_load() may return None for empty files)    
        if append_filename:
            data["yaml_file"] = str(file)    
        return data    

def parse_module(d, i, f, m, args, ch, nc=None, eval_spatial_size=None): 
    import ast
    try:
        if m == 'node_mode':
            m = d[m] 
            if len(args) > 0:  
                if args[0] == 'head_channel': 
                    args[0] = int(d[args[0]])
        t = m 
        m = getattr(torch.nn, m[3:]) if 'nn.' in m else globals()[m]  # get module
    except:
        pass
     
    selfatt, selfatt_args_index = None, -1 
    if type(args) is list:  
        for j, a in enumerate(args):    
            if isinstance(a, str):
                with contextlib.suppress(ValueError): 
                    try:
                        args[j] = locals()[a] if a in locals() else ast.literal_eval(a)
                    except:
                        args[j] = a 
            elif type(a) is dict: 
                if 'module' in a: 
                    module_ = a['module']   
                    try:     
                        module_ = getattr(torch.nn, module_[3:]) if 'nn.' in module_ else globals()[module_] 
                    except Exception as e: 
                        raise Exception(f'{module_} is maybe not import in task.py, please check. {e}')
                    module_param = a.get('param', {})
                    for k in module_param:  
                        p = module_param[k]    
                        try:
                            module_param[k] = locals()[p] if p in locals() else (getattr(torch.nn, p[3:]) if 'nn.' in p else ast.literal_eval(p))  
                        except:
                            module_param[k] = p 
                    args[j] = partial(module_, **module_param)     
                if 'selfatt' in a:
                    selfatt = a['selfatt']    
                    selfatt_args_index = j
    if selfatt_args_index != -1:
        args.pop(j)
   
    c2 = ch[-1] 
    if m in {StemBlock, HG_Stage}:
        c1, cmid, c2 = ch[f], args[0], args[1] 
        args = [c1, cmid, c2, *args[2:]]
#rf
    elif m in {BiLevelRoutingAttention_nchw,DAttentionBlock}:
        c2 = ch[f]            # 输入输出通道数不变
        args = [c2, *args]    # 自动将输入通道作为第一个参数传给模块
    elif m is ACA:   # 或者用 in {ACA}
        c2 = ch[f]            # 输出通道 = 输入通道
        args = [c2, c2] + list(args)   # ACA 需要两个参数 (dim, dim2)，这里自动将 dim 和 dim2 都设为输入通道数
    elif m is LRSA:  # 注册 LRSA
        c2 = ch[f]
        args = [c2, *args]  # 自动把上一层通道作为dim传入
    elif m is SPDConv:
        c1 = ch[f]       # 自动读取上一层特征图的输出通道数（作为 inc）
        c2 = args[0]     # 读取你在 yaml 文件里写的通道数，比如 [128]（作为 ouc）
        args = [c1, c2]  # 把这两个参数打包，准备传给 SPDConv 的 __init__
    elif m is DySample:
        c1 = ch[f]       # 极其智能：自动抓取上一层网络吐出来的通道数
        args = [c1]      # 直接把这个通道数喂给 DySample 的 in_channels
    elif m is LSKBlock:
        c1 = ch[f]       # 自动抓取上一层的通道数 (对应 d_model)
        c2 = c1
        args = [c1]      # 传给 LSKBlock
    elif m is CoordAtt:
        c1 = ch[f]
        args = [c1]  # 只需要传一个输入通道数，它会自动推导  
    elif m is DySnakeConv:
        c1 = ch[f]
        c2 = c1       # 强制让输出通道等于输入通道，保证无缝衔接
        args = [c1, c2]
    elif m is WaveletPool:
        c1 = ch[f]
        c2 = c1 * 4  # ✨ 核心修复点：强制告诉网络，通道在这里翻了 4 倍！
        args = []
    elif m is DiverseBranchBlock:
        c1 = ch[f]
        c2 = args[0]  # yaml里传进来的输出通道数
            # 根据源码 __init__，参数依次是: in_channels, out_channels, kernel_size, stride
        args = [c1, c2, 3, 1]
    elif m is ADown:
        c1 = ch[f]
        c2 = args[0]
        args = [c1, c2]
    elif m is Faster_Block:
        c1 = ch[f]
        c2 = c1  # ✨ 核心防爆改动：强行让输出通道 = 输入通道，保证 100% 即插即用
        args = [c1, c2]
    elif m is SimAM:
        args = []  # 绝对留空！让它使用默认的 e_lambda=1e-4
    elif m in {DWR,ADWR}:
        c1 = ch[f]
        c2 = c1  # ✨ 核心防爆改动：强行让输出通道 = 输入通道，保证 100% 即插即用
        args = [c1, c2]
    elif m is DeformableLKA:
        c1 = ch[f]  # 获取上一层的输出通道数（在你的网络里第6层输出是512，所以c1=512）
        c2 = c1     # 这个模块输入输出通道一致，保持不变
        args = [c1] # 将 c1 作为 dim 参数传递给 DeformableLKA 的 __init__
    elif m is Star_Block:
        c1 = ch[f]     # 获取上一层的输出通道数作为 Star_Block 的输入通道 (inc)
        c2 = args[0]   # 获取你在 yaml 里写的输出通道数 (ouc)
        args = [c1, c2] # 精确打包，传给 Star_Block 的 __init__
    elif m is UniRepLKNetBlock:
        c1 = ch[f]   # 获取上一层的输入通道数 (256)
        c2 = c1      # 让输出通道 = 输入通道 (256)
        # 根据你截图第 345 行：需要传 [输入通道, 输出通道, 11]
        args = [c1, c2, 11]
    elif m is MambaOut:
        c1 = ch[f]       # 继承上一层通道
        c2 = c1          # 保持输出维度不变
        args = [c1, c2]  # 精准传入 inc 和 dim
    elif m is FAAFusion:
        c1 = ch[f[0]]
        c2 = ch[f[1]]
        c_out = c1 + c2
        args = [[c1, c2], c_out]  # 传入两个输入通道和输出通道
        c2 = c_out  # 更新 c2 为输出通道数
    elif m is asf_attention_model:
        c1 = ch[f[0]]        # 获取第一个输入层(深层)的通道数，比如 128
        c2 = ch[f[1]]        # 获取第二个输入层(浅层)的通道数，比如 128
        # ASF的源码只接收一个 ch 参数
        args = [c1]          
        # ！！！极其重要：因为是逐元素相加，输出通道数不变，依然是 c1
        c2 = c1
    elif m is WTConv2d:
        c1 = ch[f]
        # 如果 YAML 里传了通道数就用 YAML 的，没传就默认等于输入通道数
        c2 = args[0] if len(args) > 0 else c1 
        k = args[1] if len(args) > 1 else 5
        s = args[2] if len(args) > 2 else 1
        args = [c1, c2, k, s]
    elif m is Partial_Conv:
        c1 = ch[f]
        # 简单粗暴：强制让 inc = c1, ouc = c1，完美保证进出通道都是 256！
        args = [c1, c1]
    elif m is MSBlock:
        c1, c2 = ch[f], args[0]  # c1 为上一层输入的通道数，c2 为你在 YAML 中填写的输出通道数 (如 256)
        args = [c1, c2, *args[1:]]  # 将 c1, c2 传给 MSBlock(inc, ouc, ...)
    elif m is EBlock:
        c1 = ch[f]                    # 自动读取上一层输出通道（作为 inc）
        c2 = args[0]                  # 读取你在 YAML 里写的输出通道，比如 [128]（作为 c）
        args = [c1, c2, *args[1:]]    # 把输入通道、输出通道以及后续的多尺度/扩展参数打包传给 EBlock 的 __init__
    elif m is RGCSPELAN:
            c1 = ch[f]                    # 输入通道
            c2 = args[0]                  # 输出通道 (256)
            args = [c1, c2, *args[1:]]    # 自动打包
    elif m is PKIBlock:
            c1 = ch[f]                    # 自动抓取上一层通道
            c2 = args[0]                  # 抓取 yaml 里的 256
            args = [c1, c2, *args[1:]]    # 打包传给 PKIBlock 的 __init__
    elif m is DilatedReparamConv:
            c1 = ch[f]                    # 自动抓取上一层 Concat 的输出通道
            c2 = args[0]                  # 抓取 yaml 里的 256
            k = args[1]                   # 抓取 yaml 里的 9
            args = [c1, c2, k]            # 自动打包，传给 __init__
    elif m is ScConv:
            c1 = ch[f]                    # 自动获取上一层的输入通道数 (In-Channel)
            c2 = args[0]                  # 获取你在 YAML 里写的输出通道数 (Out-Channel)
            # 如果 YAML 里还有其他参数（比如 group_num 等），也可以按需解包
            args = [c1, c2, *args[1:]]    # 打包好传给 ScConv 的 __init__
    elif m is HWD:
            c1 = ch[f]                    # 自动获取上一层的输入通道数 (in_ch)
            c2 = args[0]                  # 获取你在 YAML 里写的输出通道数 (out_ch)
            args = [c1, c2]               # 组装好参数丢给 HWD 的 __init__
    elif m is RepViTBlock:
            c1 = ch[f]                    # 自动获取上一层的输入通道数 (inp)
            c2 = args[0]                  # 获取你在 YAML 里写的输出通道数 (oup)
            # 兼容处理：如果输入输出通道不相等，它内部的 identity 会自动变成 False
            args = [c1, c2]
    elif m is DynamicConv:
            c1 = ch[f]                      # 输入通道
            c2 = args[0]                    # 输出通道
            k = args[1] if len(args) > 1 else 1  # 卷积核大小，默认1
            s = args[2] if len(args) > 2 else 1  # 步长，默认1
            args = [c1, c2, k, s]
    elif m is Converse2D:
            c1 = ch[f]             # 自动获取上一层的输入通道数 (in_channels)
            c2 = args[0]           # 获取你在 YAML 里写的输出通道数 (out_channels)
            # Converse2D 源码里强要求 in_channels == out_channels
            # 如果你在 YAML 里写和上一层不一样的通道，这里可以强制对齐，或者让它保持一致
            c2 = c1  
            kernel_size = args[1] if len(args) > 1 else 3  # 默认卷积核为3
            scale = args[2] if len(args) > 2 else 1        # 默认 scale=1
            args = [c1, c2, kernel_size, scale]
    elif m is SFS_Conv:
            c1 = ch[f]             # 获取上一层的输入通道数
            c2 = args[0]           # 获取你在 YAML 里写的输出通道数
            
            # 兼容 yaml 里不写后两个参数的情况，使用默认值
            order = args[1] if len(args) > 1 else 0.25
            filter_type = args[2] if len(args) > 2 else "FrGT"
            
            # 重新打包参数，对齐 __init__(self, in_channels, out_channels, order, filter)
            args = [c1, c2, order, filter_type]
    elif m in {StripBlock}:
            c1 = ch[f]      # 获取上一层的输入通道数
            c2 = args[0]    # 获取 YAML 里配置的输出通道数
            
            # 将输入通道和输出通道打包成 args 传给实例化函数
            # 如果你在 YAML 里写了其他的参数（比如 k1, k2），也能一并传进去
            args = [c1, c2, *args[1:]]
    elif m in {RepMBConv}:
            c1 = ch[f]      # 获取上一层的输出通道数
            c2 = args[0]    # 获取 YAML 中写的预期通道数
            
            # 为了防止网络通道缩放(width_multiple)导致前后不一致触发 assert inc==ouc 报错
            # 我们强制让它的输出通道等于输入通道
            if c1 != c2:
                print(f"⚠️ 警告: RepMBConv 强制要求输入输出通道一致。自动将 {c2} 修正为 {c1}")
                c2 = c1
            
            # 传参给 RepMBConv(inc, ouc, ratio)
            args = [c1, c2, *args[1:]]
    elif m is FourierConv:
        # 1. 确保 c1（输入通道）正确获取（如果是单输入或多输入 Concat 后的通道）
        # 通常框架在进入 switch 前会计算好 c1 = ch[f] 或列表求和，如果没有，手动补上：
        if isinstance(f, int):
            c1 = ch[f]
        else:
            c1 = sum([ch[x] for x in f])
            
        # 2. 确定 c2（输出通道）。如果你的 YAML 里写的是 [256, [40, 40], 1]，
        # 那么 args[0] 就是你的输出通道数 (256)
        c2 = args[0]  
        
        # 3. 把 size 和 stride 传进去，重构 args
        # 假设 YAML 里传的是：- [256, [40, 40], 1] 
        # 此时 args[0] 是 256（c2），args[1] 是 [40, 40]，args[2] 是 1
        # 所以最终模块初始化需要的参数是：(c1, c2, size, s)
        size = args[1]
        s = args[2] if len(args) > 2 else 1
        
        args = [c1, c2, size, s]
    # 在 task.py 的模块映射字典或解析逻辑中添加：
    elif m in {DRFD}:
        c1, c2 = ch[f], args[0]
        args = [c1, c2]
    elif m in {FDConv}:
        c1, c2 = ch[f], args[0]
        args = [c1, c2, *args[1:]]
    elif m in {iRMB}:
        c1, c2 = ch[f], args[0]
        args = [c1, c2, *args[1:]]
    elif m in {MSCB}:
        c1, c2 = ch[f], args[0]
        args = [c1, c2, *args[1:]]
    elif m in {GDSAFusion,SFC_G2}:
        c1 = [ch[x] for x in f]
        c2 = args[0]
        args = [c1, c2, *args[1:]]
    elif m in {InceptionDWConv2d}:
        c1, c2 = ch[f], args[0]
        args = [c1, c2, *args[1:]]
    elif m in {RepHMS}:
        c1, c2 = ch[f], args[0]
        args = [c1, c2, *args[1:]]
    elif m in {HyperACE}:
        c_list = [ch[x] for x in f]
        assert len(c_list) == 3, f"HyperACE expects 3 inputs, but got {len(c_list)}"
        assert len(set(c_list)) == 1, f"HyperACE input channels must be equal, but got {c_list}"
        c1 = c_list[0]
        c2 = args[0]
        args = [c1, c2, *args[1:]]
    elif m in {RepStem}:
        c1, c2 = ch[f], args[0]
        args = [c1, c2, *args[1:]]
    elif m in {PSConv}:
        c1, c2 = ch[f], args[0]
        args = [c1, c2, *args[1:]]
    elif m in {DPCF}:
        c1 = [ch[x] for x in f]
        assert len(c1) == 2, f"DPCF expects 2 inputs, but got {len(c1)}"
        c2 = args[0]
        args = [c1, c2, *args[1:]]
    elif m in {MFM}:
        c1 = [ch[x] for x in f]
        assert len(c1) == 2, \
            f"MFM expects 2 inputs, but got {len(c1)}"
        c2 = args[0]
        args = [c1, c2, *args[1:]]
    elif m in {PST}:
        assert isinstance(f, list) and len(f) == 2, \
            f"PST expects 2 inputs, but got f={f}"
        c1 = ch[f[0]]
        c_up = ch[f[1]]
        c2 = args[0]
        args = [c1, c_up, c2, *args[1:]]
    elif m is HFP:
        c1 = ch[f]
        c2 = c1
        args = [c1, *args]
    elif m is SDP:
        in_dim = [ch[x] for x in f]
        args = [in_dim, *args]
        c2 = args[1]
    elif m is FAENetBlock:
        c2 = 3              # 3 进 3 出，写死更稳
        args = list(args)
    














    elif m in {RepNCSPELAN4, CSPLayer, ConvNormLayer_fuse, SCDown, ESMoE}:     
        c1, c2 = ch[f], args[0]
        args = [c1, c2, *args[1:]]
    elif m in {TransformerEncoderBlock}:    
        c2 = ch[f]  
        args = [c2, *args]
    elif m is Concat:    
        c2 = sum(ch[x] for x in f)    
    elif m in {ContrastDrivenFeatureAggregation, DownsampleConv, GQL}: # attention
        c2 = ch[f]  
        args = [c2, *args]     
    elif m in {PSConv, ADown, Conv, FreqLAWDS, RouterLAWDS, EdgeLAWDS}: # Conv / downsample   
        c1, c2 = ch[f], args[0]   
        args = [c1, c2, *args[1:]]  
    elif m in {InceptionDWBlock, GlobalBlock, LocalBlock, OPE}: # module
        c1, c2 = ch[f], args[0]
        args = [c1, c2, *args[1:]]  
    elif m in {RepHMS, MANet, C3_Block, C2f_Block, C3k2_Block, MetaFormer_Block, MetaFormer_Mona, MetaFormer_SEFN, MetaFormer_Mona_SEFN}: # Block
        c1, c2 = ch[f], args[0]
        if selfatt is not None: 
            args = ([c1, c2, *args[1:]], {'selfatt':selfatt})
        else:
            args = [c1, c2, *args[1:]] 
    elif m is NCHW2NLC2NCHW:   
        c2 = ch[f]  
        args = [c2, *args]
    elif m in {HyperComputeModule}:    
        c2 = ch[f]   
        args = [c2, *args]  
    elif m is HyperACE:
        c1 = ch[f[1]]  
        c2 = args[0]   
        args = [c1, c2, *args[1:]]    
    elif m is FullPAD_Tunnel:
        c2 = ch[f[0]]
    elif m in {CIDAF, WDAF, MFM, MultiScalePCA, MultiScalePCA_Down}: # featurefusion 
        c1 = [ch[i] for i in f] 
        c2 = args[0]
        args = [c1, c2, *args[1:]]
    elif m in {FocusFeature, DynamicFrequencyFocusFeature, AlignmentGuidedFocusFeature}:   
        c1 = [ch[i] for i in f]    
        c2 = c1[1]
        args = [c1, *args] 
    # --------------GOLD-YOLO--------------     
    elif m in {SimFusion_4in, AdvPoolFusion}: 
        c2 = sum(ch[x] for x in f)
    elif m is SimFusion_3in:
        c1 = [ch[x] for x in f]   
        c2 = args[0]
        args = [c1, c2]   
    elif m in {IFM, TopBasicLayer}:
        c1 = ch[f]
        c2 = sum(args[0]) 
        args = [c1, *args]
    elif m in {InjectionMultiSum_Auto_pool, InjectionMultiSum_Auto_pool_Fourier}:
        c1 = ch[f[0]]
        c2 = args[0]
        args = [c1, c2, *args[1:]]
    elif m is PyramidPoolAgg:  
        c1 = sum(ch[x] for x in f)
        c2 = args[0]     
        args = [c1, c2, *args[1:]]   
    # --------------GOLD-YOLO--------------
    elif m is Zoom_cat:  
        c2 = sum(ch[x] for x in f)
    elif m is ScalSeq:
        c1 = [ch[x] for x in f]
        c2 = args[0]     
        args = [c1, c2]  
    elif m is Add:
        c2 = ch[f[-1]]    
    elif m is asf_attention_model: 
        c2 = ch[f[0]]
        args = [c2, *args]
    elif m is HFP:
        c2 = ch[f]    
        args = [c2, *args]
    elif m is SDP:
        c1 = [ch[x] for x in f]
        c2 = args[0]
        args = [c1, c2, *args[1:]]
    elif m is ChannelTransformer:
        c1 = [ch[x] for x in f]    
        c2 = c1 + ([None] if len(c1) == 3 else [])
        img_size = eval_spatial_size[0] if eval_spatial_size is not None else 640 
        args = [c1, img_size, *args]     
    elif m is MSBlock_GQL:  
        c1 = ch[f[0]]
        c2 = args[0]
        args = [c1, c2, *args[1:]]  
    elif m is HG_Stage_MSBlock:     
        c1, cmid, c2 = ch[f[0]], args[0], args[1]
        args = [c1, cmid, c2, *args[2:]]
    elif m in {GetRGBModalityTensor, GetNPYModalityTensor}:  
        if m is GetRGBModalityTensor:   
            c2 = 3    
        else:
            c2 = 1  
    elif m in {GetIndexOutput}:   
        c2 = ch[f][args[0]]  
    elif m in {DFINETransformer, DQDFINETransformer}:
        args["feat_channels"] = [ch[x] for x in f]
        args["num_classes"] = nc    
        args["eval_spatial_size"] = eval_spatial_size
    elif m in {ConvNeXt_Tiny, ConvNeXt_Small, ConvNeXt_Base, ConvNeXt_Large}:
        t = str(m)[8:-2].replace('__main__.', '')  # module type   
        m = m(**args)
        c2 = m.dims 
    elif isinstance(m, str):   
        t = m
        # if len(args) == 2:        
        #     m = timm.create_model(m, pretrained=args[0], pretrained_cfg_overlay={'file':args[1]}, features_only=True)
        # elif len(args) == 1:  
        pretrained = args[0] if isinstance(args, list) and len(args) > 0 else False    
        m = timm.create_model(m, pretrained=pretrained, features_only=True)   
        c2 = m.feature_info.channels()     
    else:
        c2 = ch[f] 
    
    if isinstance(m, type) == False and type(m) is not str:    
        m_ = m
    else:
        if type(args) is dict:
            m_ = m(**args) 
        elif type(args) is list:  
            m_ = m(*args)  # module    
        else:
            m_ = m(*args[0], **args[1])
        t = str(m)[8:-2].replace('__main__.', '')  # module type 
    m_.np = sum(x.numel() for x in m_.parameters())  # number params 
    m_.i, m_.f, m_.type = i, f, t  # attach index, 'from' index, type     
     
    return m_, c2, t, args   

def parse_model(d, ch, nc, eval_spatial_size, verbose=True):     
    if verbose:
        logger.info(ORANGE + f"{'':>3}{'from':>10}{'params':>10}  {'module':<60}{'arguments':<30}" + RESET)     
    layer_index, ch = 0, [ch]     
    backbone_layers, encoder_layers, decoder_model, save, c2 = [], [], None, [], ch[-1]  # layers, savelist, ch out  
    
    if verbose:
        logger.info(BLUE + "-"*40 + "BackBone" + "-"*40 + RESET)
    for f, m, args in d["backbone"]:
        
        m_, c2, t, args = parse_module(d, layer_index, f, m, args, ch, eval_spatial_size=eval_spatial_size)
  
        if verbose:
            logger.info(ORANGE + f"{layer_index:>3}{str(f):>10}{m_.np:10.0f}  {t:<60}{str(args):<30}" + RESET)  # print   
        
        save.extend(x % layer_index for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist    
        backbone_layers.append(m_)    
        if layer_index == 0:
            ch = []
        ch.append(c2)

        layer_index += 1
    
    if verbose: 
        logger.info(BLUE + "-"*40 + "Enchoder" + "-"*40 + RESET)
    for f, m, args in d["encoder"]:
     
        m_, c2, t, args = parse_module(d, layer_index, f, m, args, ch, eval_spatial_size=eval_spatial_size)   

        if verbose:
            logger.info(ORANGE + f"{layer_index:>3}{str(f):>10}{m_.np:10.0f}  {t:<60}{str(args):<30}" + RESET)  # print
        
        save.extend(x % layer_index for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist
        encoder_layers.append(m_)
        ch.append(c2)
    
        layer_index += 1    
     
    if verbose:
        logger.info(BLUE + "-"*40 + "Decoder" + "-"*40 + RESET)  
    for f, m, args in d["decoder"]:     
   
        m_, c2, t, args = parse_module(d, layer_index, f, m, args, ch, nc, eval_spatial_size)

        if verbose:  
            logger.info(ORANGE + f"{layer_index:>3}{str(f):>10}{m_.np:10.0f}  {t:<60}{str(args):<30}" + RESET)  # print
    
        save.extend(x % layer_index for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist
        decoder_model = m_    
        ch.append(c2)   
    
    # print(ch)     
    return nn.Sequential(*backbone_layers), nn.Sequential(*encoder_layers), decoder_model, sorted(save) 
