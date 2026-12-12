"""Full resume state and weights-only model exports."""
import hashlib
import json
from pathlib import Path

import torch

from .neural import Network

RULES="freestyle-15-current-player-v1"


def save(folder,name,kind,config,learner,replay,rng,stats,*,extension=None):
    metadata=dict(schema=1,rules=RULES,kind=kind,config=vars(config),stats=stats,
                  torch=str(torch.__version__),cuda=torch.version.cuda)
    if extension is not None:
        metadata["architecture"]="global_context_v1" if getattr(config,"global_context",False) else "local_v1"
        metadata["training_mode"]=extension["mode"]
        if extension["mode"]=="enhanced":
            metadata["features"]=extension["features"]
    if kind == "az":
        metadata["architecture"] = learner.model.architecture
    weights=dict(metadata=metadata,model=learner.model.state_dict())
    full=dict(**weights,optimizer=learner.optimizer.state_dict(),replay=replay,rng=rng.bit_generator.state,
              cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if learner.device.type=="cuda" else [])
    if kind=="ddqn":
        full["target"]=learner.target.state_dict()
    if extension is not None:
        full["extension"]=extension
    digests={}
    for suffix,data in (("model.pt",weights),("resume.pt",full)):
        path=folder/f"{name}.{suffix}"
        temporary=path.with_suffix(".tmp")
        torch.save(data,temporary)
        temporary.replace(path)
        with path.open("rb") as file:
            digests[path.name]=hashlib.file_digest(file,"sha256").hexdigest()
    manifest=folder/f"{name}.json"
    temporary=manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(metadata=metadata,sha256=digests),indent=2)+"\n",encoding="utf8")
    temporary.replace(manifest)


def validate(metadata,kind):
    if metadata["schema"]!=1 or metadata["rules"]!=RULES or metadata["kind"]!=kind:
        raise ValueError("Incompatible checkpoint schema, rules or model type")


def load_model(path,kind,device):
    data=torch.load(Path(path),map_location=device,weights_only=True)
    metadata=data["metadata"]
    validate(metadata,kind)
    cfg=metadata["config"]
    architecture=metadata.get("architecture","local_v1")
    model=Network(kind,cfg["width"],cfg["blocks"],architecture=architecture).to(device)
    model.load_state_dict(data["model"])
    return model.eval(),metadata
