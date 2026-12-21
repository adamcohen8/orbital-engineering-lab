"""Open eight-mechanism study with sixteen matched reporting offsets."""

import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

from sim.orbint.interface import execute


def sample(mode="exhaustive", budget_pairs=128):
    study=runpy.run_path(str(Path(__file__).with_name("policy_study.py")))
    request,a,b,c=study["generate"]("altitude",expanded=True)
    request["models"]=[m for m in request["models"] if m["mechanism"] in {
        "passive_drift","unknown","measurement_bias","catalog_discontinuity","fixed_schedule",
        "period","altitude","ground_track","single_correction"}]
    return dict(request=request,snapshot=a,expected_sha256=a["sha256"],
        offsets_km_km_s=[[i*1e-5,0,0,0,0,0] for i in range(-8,8)],mode=mode,budget_pairs=budget_pairs),b,c


def call(operation,**inputs):
    response=execute(operation,inputs=inputs,full=True)
    if not response["ok"]:
        raise ValueError(response["error"])
    return response["result"]


def run(root, mode="exhaustive", budget_pairs=128):
    inputs,b,c=sample(mode=mode, budget_pairs=budget_pairs)
    plan=call("compile_survey",**inputs)
    state=call("start_survey",root=root,plan=plan,expected_sha256=plan["sha256"])
    while state["status"]=="running":
        action=state["stage"]
        args=dict(root=root,handle=state["handle"],generation=state["generation"])
        if action!="advance_survey":
            snapshot=b if action=="rank_survey" else c
            args.update(snapshot=snapshot,expected_sha256=snapshot["sha256"])
        state=call(action,**args)
    return state


if __name__=="__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(run(folder),indent=2))
