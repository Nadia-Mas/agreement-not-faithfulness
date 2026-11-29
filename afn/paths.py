"""All file locations used by the pipeline, in one place.

Set the environment variables below to run the pipeline on your own machine. The defaults are the
paths of the original study server, so the code also runs there unchanged.

  AFN_ROOT              working directory; every intermediate file and result is written under it
  AFN_MIMIC_CXR_JPG     MIMIC-CXR-JPG 2.1.0 root (contains files/ and the CheXpert/NegBio label CSVs)
  AFN_MS_CXR_CSV        MS-CXR 1.1.0 MS_CXR_Local_Alignment_v1.1.0.csv
  AFN_CHEST_IMAGENOME   Chest ImaGenome 1.0.0 silver_dataset/scene_graph directory
  AFN_HF_CACHE          Hugging Face hub cache holding the model snapshots (see scripts/data/download_models.py)
"""
import os
from pathlib import Path


def _p(var, default):
    return Path(os.environ.get(var, default)).expanduser()


ROOT = _p('AFN_ROOT', '/raid/trf553/vlm-faithfulness')
MIMIC_RAW = _p('AFN_MIMIC_CXR_JPG', '/raid/den365/TexoGRCD/raw/mimic-cxr-jpg/2.1.0')
# Images used by the pipeline. The original server kept a verified local copy of the needed files;
# elsewhere the MIMIC-CXR-JPG root itself is used (image paths in the manifest are relative to it).
IMAGES = _p('AFN_MIMIC_CXR_JPG', str(ROOT / 'data/mimic-cxr-jpg'))
MS_CXR_CSV = _p('AFN_MS_CXR_CSV', '/raid/den365/dataset/ms-cxr/1.1.0/MS_CXR_Local_Alignment_v1.1.0.csv')
IMAGENOME_SCENE_GRAPHS = _p('AFN_CHEST_IMAGENOME', '/raid/den365/TexoGRCD/raw/chest-imagenome/1.0.0/silver_dataset/scene_graph')
HF_CACHE = _p('AFN_HF_CACHE', '/raid/trf553/huggingface/hub')            # MedGemma-1.5, NEXUS
HF_CACHE_EXTRA = _p('AFN_HF_CACHE', '/raid/den365/hf_cache/hub')         # Qwen3-VL-8B, MedGemma-1, MedVLM-R1

EXP = ROOT / 'experiments/faithfulness_v1'
OUT = EXP / 'v4_36regions'


def _latest(pattern):
    hits = sorted(ROOT.glob(pattern))
    if not hits:
        raise FileNotFoundError(f'{ROOT}/{pattern}: run the data preparation steps first (see README)')
    return hits[-1]


def phase1_run():
    """Newest Phase 1 run directory (manifest.json, anatomy_manifest.json)."""
    return _latest('phase1/run_*')


def anatomy():
    """Image-bounded Chest ImaGenome region boxes for every image."""
    return _latest('phase3/anatomy_*/anatomy_manifest_image_bounded.json')
