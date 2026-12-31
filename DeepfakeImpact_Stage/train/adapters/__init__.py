"""
Adapters module for Gen_Deepfake Benchmark.

This module contains detector adapters (equivalent to detectors).
Each adapter wraps a specific deepfake detection method.
"""

from .base_adapter import BaseAdapter
from .registry import ADAPTER
from .dcl_adapter import DCLAdapter
from .stil_adapter import STILAdapter
from .ucf_adapter import UCFAdapter
from .effort_adapter import EffortAdapter
from .core_adapter import CoreAdapter
from .ffd_adapter import FFDAdapter
from .i3d_adapter import I3DAdapter
from .capsule_adapter import CapsuleAdapter
from .facexray_adapter import FaceXrayAdapter
from .ftcn_adapter import FTCNAdapter
from .tall_adapter import TALLAdapter
from .xceptionnet_adapter import XceptionNetAdapter
from .efficientnet_adapter import EfficientNetAdapter
from .cnn_aug_adapter import CNNAugAdapter
from .recce_adapter import RecceAdapter
from .rfm_adapter import RFMAdapter
from .sia_adapter import SIAAdapter
from .uia_vit_adapter import UIAViTAdapter
from .pcl_adapter import PCLAdapter
from .multi_attention_adapter import MultiAttentionAdapter
from .lsda_adapter import LSDAAdapter
from .meso4_adapter import Meso4Adapter
from .sbi_adapter import SBIAdapter
from .sladd_adapter import SLADDAdapter
from .spsl_adapter import SPSLAdapter
from .srm_adapter import SRMAdapter
from .timetransformer_adapter import TimeSformerAdapter
from .dspfwa_adapter import DSPFWAAdapter
from .localr_adapter import LocalRAdapter
from .sstgnn_adapter import SSTGNNAdapter
from .d3_adapter import D3Adapter
from .mintime_adapter import MINTIMEAdapter

__all__ = ['BaseAdapter', 'ADAPTER', 'DCLAdapter', 'STILAdapter', 'UCFAdapter', 'EffortAdapter', 'CoreAdapter', 'FFDAdapter', 'I3DAdapter', 'CapsuleAdapter', 'FaceXrayAdapter', 'FTCNAdapter', 'TALLAdapter', 'XceptionNetAdapter', 'EfficientNetAdapter', 'CNNAugAdapter', 'RecceAdapter', 'RFMAdapter', 'SIAAdapter', 'UIAViTAdapter', 'PCLAdapter', 'MultiAttentionAdapter', 'LSDAAdapter', 'Meso4Adapter', 'SBIAdapter', 'SLADDAdapter', 'SPSLAdapter', 'SRMAdapter', 'TimeSformerAdapter', 'DSPFWAAdapter', 'LocalRAdapter', 'SSTGNNAdapter', 'D3Adapter', 'MINTIMEAdapter']
