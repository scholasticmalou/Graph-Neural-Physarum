"""Read Git objects at a fixed revision. Never import or run upstream code."""
from pathlib import Path
from subprocess import check_output
import ast
import hashlib
import json
import sys
import tomllib

REV="09d5943f834cb029c1e8e3964ff355411e0ed66f"
repo=Path(sys.argv[1]).resolve()
files={}


def git(*args):
    return check_output(["git","-C",str(repo),*args])


def source(name):
    blob=git("show",f"{REV}:{name}")
    files[name]=hashlib.sha256(blob).hexdigest()
    return blob.decode("utf-8")


def function(tree,name):
    for part in name.split("."):
        tree,=[v for v in tree.body if isinstance(v,(ast.FunctionDef,ast.ClassDef)) and v.name==part]
    return tree


def calls(tree,name):
    return [n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func)==name]


def count(block,depth,expected):
    loop,=[v for v in block.body if isinstance(v,ast.For)]
    assert not any(isinstance(n,(ast.Break,ast.Continue)) for n in ast.walk(loop))
    totals={}
    for f,(each,outside) in expected.items():
        assert len(calls(loop,f))==each and len(calls(block,f))==each+outside
        totals[f]=each*depth+outside
    assert not any(calls(block,k) for k in ("torch.autograd.grad","torch.autograd.backward","loss.backward"))
    return totals


def wireless():
    src=source("wireless/main.py")
    defaults={}
    for c in calls(ast.parse(src),"parser.add_argument"):
        for option in c.keywords:
            if option.arg=="default" and isinstance(option.value,(ast.Constant,ast.List)):
                defaults[c.args[0].value[2:]]=ast.literal_eval(option.value)
    assert defaults["unrolled_primal"] and defaults["lambda_sampler"]=="hybrid"
    assert defaults["training_modes"]==["primal","dual"]
    assert defaults["n"]==defaults["m"]==100 and defaults["metric"]=="rates"
    assert "cycle % num_epochs['dual'] !=0 or cycle == 0" in src
    assert "'primal': 256" in src and "range(args.num_cycles)" in src
    launch=source("scripts/wireless/01_train.sh")
    assert "main.py --device cuda:0 --lr_main" in launch
    assert not any(k in launch for k in ("--primal_num_blocks","--dual_num_blocks","--num_cycles"))
    train=ast.parse(source("wireless/core/trainer.py"))
    caller=function(train,"Trainer.unroll_DA")
    p,d=defaults["primal_num_blocks"],defaults["dual_num_blocks"]
    assert "range(self.dual_model.dual_num_blocks)" in ast.unparse(caller)
    totals=count(caller,d,{"self.primal_model":(1,1),"self.dual_model":(1,0),
                            "calc_rates":(1,1),"self.primal_model.loss":(1,1)})
    assert ast.unparse(calls(caller,"self.dual_model")[0].args[2])=="rates"
    modules=ast.parse(source("wireless/core/modules.py"))
    primal=ast.unparse(function(modules,"PrimalModel.forward"))
    assert "range(self.args.primal_num_blocks)" in primal and "torch.sigmoid(p)" in primal
    assert "range(num_iters)" in ast.unparse(function(modules,"DualModel.DA"))
    assert "compute_study.py" in source("scripts/wireless/11_table3.sh")
    timing=source("wireless/compute_study.py")
    assert "with torch.no_grad():" in timing and "timed(lambda: tr.unroll_DA(data=data))" in timing
    assert "p_ours = out[-1][1]" in timing
    # Hypothetical workload of a literal rate -> equilibrium substitution.
    # One response per scenario. No validation/backward/timing repeats in these counts.
    C=defaults["num_cycles"]
    a=(C-1)//defaults["num_epochs_dual"]
    samples=defaults["num_samplers"]
    per_primal=defaults["num_iters"]*10 + (d+1)*samples + (p+1)*samples
    raw=ast.unparse(function(train,"Trainer.train"))
    for term in ("num_samplers=10","range(len(p))","num_graphs=num_graphs * num_samplers"):
        assert term in raw
    return dict(defaults={k:defaults[k] for k in ("m","n","r_min","metric","P_maxdBm","mu_init",
        "mu_uncons","lambda_sampler","num_samplers","num_iters","constrained_subnetwork",
        "primal_num_blocks","dual_num_blocks","num_cycles","num_epochs_dual","num_samples_train")},
        per_forward=totals,primal_blocks=p*(d+1),extra_quality_recalculation=1,
        training_estimate=dict(assumptions="full default loops, 256 single-network primal items per pass, no caching",
            primal_passes=a,primal_item_queries=per_primal,primal_rate_vectors=a*256*per_primal,
            dual_rate_vectors=C*defaults["num_samples_train"]*(d+1)))


def quadratic():
    cfg=tomllib.loads(source("qp/aux/config/n1000_I.toml"))
    launch=source("scripts/qp/02_train.sh")
    assert "NEPOCHS:-100" in launch
    assert "gen_1k.py 1000 562 125" in source("scripts/qp/01_data.sh")
    gen=ast.parse(source("qp/exp/data/gen_1k.py"))
    decision,=calls(gen,"cp.Variable")
    assert ast.unparse(decision)=="cp.Variable(n)"
    assert "A @ x <= b" in ast.unparse(gen)
    assert "table1_rows.py" in source("scripts/qp/10_table1.sh")
    entry=source("qp/exp/analysis/table1_rows.py")
    assert "with torch.no_grad():" in entry and "o[3][-1]" in entry
    assert "actor_model = ACTOR_ARCHITECTURE(*dmodel_args)" in source("qp/main.py")
    models=ast.parse(source("qp/core/nn/gnn.py"))
    factory=ast.parse(source("qp/utils/utils_training.py"))
    expr,=[v.value for v in ast.walk(function(factory,"choose_actor_model")) if isinstance(v,ast.Return)
           and "rolloutGNN" in ast.unparse(v.value)]
    arguments=[k.arg for k in function(models,"rolloutGNN.__init__").args.args[1:]]
    actual={name:cfg[attr.attr] for name,attr in zip(arguments,expr.elts[1:],strict=True)
            if isinstance(attr,ast.Attribute)}
    assert actual["K"]==3 and actual["nGNNLayers"]==1
    assert "GNN_block(nFeatures, K, nGNNLayers, n_hidden)" in ast.unparse(function(models,"rolloutGNN.__init__"))
    depth=actual["nLayers"]
    totals=count(function(models,"rolloutGNN.forward"),depth,{"critic":(1,1)})
    assert "self.actor_layers[l]" in ast.unparse(function(models,"rolloutGNN.forward"))
    return dict(n=cfg["n"],m=cfg["m"],r=cfg["r"],inequalities=cfg["m"]+2*cfg["r"],
                continuous=True,primal_depth=cfg["nLayers"],dual=actual,
                critic_calls=totals["critic"],primal_blocks=cfg["nLayers"]*totals["critic"],
                epochs_config=cfg["nEpochs"],launcher_default_arg=100)


def audit():
    paths=git("ls-tree","-r","--name-only",REV).decode().splitlines()
    for file in ("README.md","qp/utils/utils_data.py","wireless/core/gnn.py",
                 "wireless/utils.py","qp/core/training/critic_training.py"):
        source(file)
    return dict(repository="https://github.com/SMRhadou/CDU",revision=REV,
        tree=git("rev-parse",REV+"^{tree}").decode().strip(),files=len(paths),
        licenses=[f for f in paths if Path(f).name.lower().startswith(("license","copying"))],
        checkpoints=[f for f in paths if f.endswith((".pth",".pt",".ckpt"))],
        qp=quadratic(),wireless=wireless(),sha256=files)


if __name__=="__main__":
    report=audit()
    if len(sys.argv)==3:
        with Path(sys.argv[2]).open("x",encoding="utf8") as f:
            json.dump(report,f,indent=1)
    print(json.dumps({k:v for k,v in report.items() if k!="sha256"},indent=1))
