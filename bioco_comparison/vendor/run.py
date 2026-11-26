"""One command: train every seed, then evaluate the frozen selected models."""
from types import SimpleNamespace
from threadpoolctl import threadpool_limits
from train import parser,run as train
from evaluate import run as evaluate


if __name__=='__main__':
    p=parser();a=p.parse_args()
    if min(a.features,a.pathways,a.width,a.heads,a.eval_every,a.patience,a.batch_size,a.cpu_threads)<1 or a.batch_size<2 or a.epochs<0 or a.lr<=0 or a.batch_size%2 or a.width%a.heads or len(set(a.seeds))!=len(a.seeds) or min(a.noise_style,a.noise_independent,a.noise_context,a.consistency_weight)<0:p.error('Invalid configuration')
    with threadpool_limits(limits=a.cpu_threads):
        train(a);evaluate(SimpleNamespace(data=a.data,run=a.output,device=a.device,cpu_threads=a.cpu_threads))
