"""OOD color-palette shift without changing scene structure or test seeds."""
import runpy
import torch
import train_adaptive_64 as task

task.PALETTE=torch.tensor([
    [.32,.58,.76], [.78,.38,.59], [.44,.77,.52], [.72,.68,.39]
])
runpy.run_module('analyze_64_focus',run_name='__main__')
