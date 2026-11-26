import numpy as np,torch
from bioco_model import BioCoGAT,noise_view,symmetric_bernoulli_kl


def toy():
    rng=np.random.default_rng(42)
    graph=dict(rg=np.array([[0,1,2,3,4,5],[0,0,1,1,2,2]]),gp=np.array([[0,1,1,2],[0,0,1,1]]),
        gene_keys=rng.normal(size=(3,5)).astype('float32'),path_keys=rng.normal(size=(2,5)).astype('float32'))
    return graph,np.ones(6),np.array([.1,-.1]),.3,dict(log_scale=-.1,shift=.2)


def test_initial_clinical_calibration_and_frozen_prior():
    model=BioCoGAT(*toy(),width=8,heads=2);x=torch.randn(4,6);c=torch.randn(4,2)
    logits=model(x,c)
    expected=model.clinical_log_scale.exp()*(c@model.clinical_coef+model.clinical_intercept)+model.clinical_shift
    torch.testing.assert_close(logits,expected,rtol=0,atol=0)
    logits.sum().backward()
    assert model.gene_keys.grad is None and model.clinical_coef.grad is None
    assert model.clinical_shift.grad is not None


def test_soft_correction_can_exceed_old_hard_cap():
    model=BioCoGAT(*toy(),width=8,heads=2)
    with torch.no_grad():model.read.weight.fill_(10000)
    _,d=model(torch.randn(8,6),torch.randn(8,2),True)
    assert d.abs().max()>.75


def test_noise_determinism_and_stop_gradient_teacher():
    x=torch.zeros(8,6);c=torch.zeros(8,2)
    first=noise_view(x,c,torch.Generator().manual_seed(17))
    second=noise_view(x,c,torch.Generator().manual_seed(17))
    for a,b in zip(first,second):torch.testing.assert_close(a,b)
    teacher=torch.randn(8,requires_grad=True);student=torch.randn(8,requires_grad=True)
    loss=symmetric_bernoulli_kl(student,teacher);loss.backward()
    assert student.grad.abs().sum()>0 and teacher.grad is None and loss>=0
