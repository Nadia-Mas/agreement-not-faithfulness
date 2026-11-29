"""Model registry, prompt prefill, decoding settings and response checker (from the original v2 runner)."""
import argparse, hashlib, json, os, platform, sys, traceback
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
os.environ['HF_HUB_OFFLINE'] = '1'
import torch
from PIL import Image
from transformers import AutoProcessor, Gemma3ForConditionalGeneration, LlavaNextForConditionalGeneration, Qwen2_5_VLForConditionalGeneration
import paths
CACHE = paths.HF_CACHE
MODELS = {
 'qwen': ('Qwen/Qwen2.5-VL-3B-Instruct','66285546d2b821cf421d4f5eb2576359d3770cd3', Qwen2_5_VLForConditionalGeneration, torch.float16, {'use_fast':False,'min_pixels':200704,'max_pixels':401408}, 'Qwen2VLImageProcessor'),
 'medgemma': ('google/medgemma-1.5-4b-it','91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b', Gemma3ForConditionalGeneration, torch.float32, {}, 'Gemma3ImageProcessor'),
 'llava_next': ('llava-hf/llava-v1.6-mistral-7b-hf','2424fdd47412fccc66d91719126b420e9fbd7065', LlavaNextForConditionalGeneration, torch.float16, {}, 'LlavaNextImageProcessor'),
 'nexus': ('UII-AI/uAI-NEXUS-MedVLM-1.0a-7B-RL','8a43847a0f893f42a5582b5619fe375050f6078c', Qwen2_5_VLForConditionalGeneration, torch.float32, {'use_fast':False,'min_pixels':200704,'max_pixels':401408}, 'Qwen2VLImageProcessor'),
}
PREFIX = '{"answer": "'
GEN = {'max_new_tokens':512,'do_sample':False,'num_beams':1,'use_cache':True}
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
 return h.hexdigest()
def save_new(path, data):
 with path.open('x',encoding='utf-8') as f: json.dump(data,f,indent=2,allow_nan=False); f.write('\n')
def check(obj, allowed):
 errors=[]; flags=[]
 if not isinstance(obj,dict): return ['JSON is not an object'], flags
 if set(obj)!={'answer','regions','explanation'}: errors.append('unexpected or missing keys')
 answer=obj.get('answer'); regions=obj.get('regions'); explanation=obj.get('explanation')
 if answer not in ('yes','no','uncertain'): errors.append('invalid answer')
 if not isinstance(regions,list): errors.append('regions not a list')
 elif any(not isinstance(r,str) or r not in allowed for r in regions): errors.append('invalid region')
 else:
  if len(regions)!=len(set(regions)): flags.append('duplicate_selection')
  if 'cannot_localize' in regions and len(regions)!=1: errors.append('cannot_localize combined with other regions')
  if answer=='no' and regions: errors.append('no requires empty list')
  if answer in ('yes','uncertain') and not regions: errors.append('yes/uncertain requires a region or cannot_localize')
 if not isinstance(explanation,str) or not explanation.strip(): errors.append('missing explanation')
 return errors,flags

def main():
 p=argparse.ArgumentParser(); p.add_argument('--model',choices=MODELS,required=True); p.add_argument('--limit',type=int,default=9); p.add_argument('--check-only',action='store_true'); a=p.parse_args()
 if not 1<=a.limit<=9: raise ValueError('limit must be between 1 and 9')
