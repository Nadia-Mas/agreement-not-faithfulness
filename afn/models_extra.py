from pathlib import Path
import torch
def patch(B):
    from transformers import Gemma3ForConditionalGeneration as G, Qwen2VLForConditionalGeneration as Q2, Qwen3VLForConditionalGeneration as Q3
    q={'use_fast':False,'min_pixels':200704,'max_pixels':401408}
    B.MODELS.update({'qwen3vl8b':('Qwen/Qwen3-VL-8B-Instruct','0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',Q3,torch.float32,q,'Qwen2VLImageProcessor'),
     'medvlmr1':('JZPeterPan/MedVLM-R1','d256f2cfdf98c6872c1dc9f20b7dd52f49374fe9',Q2,torch.float32,q,'Qwen2VLImageProcessor'),
     'medgemma4b':('google/medgemma-4b-it','290cda5eeccbee130f987c4ad74a59ae6f196408',G,torch.float32,{},'Gemma3ImageProcessor')})
    import paths; B.CACHE=paths.HF_CACHE_EXTRA
