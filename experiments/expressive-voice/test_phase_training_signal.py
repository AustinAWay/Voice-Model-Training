import random
import unittest
import torch
from torch import nn
from torch.nn import functional as F
from darian_phase_clock import PhaseClockDecoder,continuity_losses
from fit_phase_clock import objective
from tiny_voca.losses import SpectralLoss


class FixedEvaluator(nn.Module):
    def __init__(self):
        super().__init__()
        self.filter=nn.Conv1d(1,4,5,padding=2).requires_grad_(False)

    def forward(self,real,wave):
        return self.filter(real[:,None]).detach(),self.filter(wave[:,None])

    def generator_terms(self,pair):
        real,generated=pair
        loss=(generated-real).abs().mean()
        return loss,{'feature_matching':loss}


class PhaseTrainingSignalTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(19)

    def test_advance_loss_cannot_detect_constant_frequency_offsets(self):
        phase=torch.randn(1,513,20)
        offsets=torch.randn(1,513,1)
        advance,group=continuity_losses(phase+offsets,phase,torch.ones_like(phase))
        self.assertLess(float(advance),1e-6)
        self.assertGreater(float(group),.5)

    def test_waveform_supervision_reaches_alignment_head_without_training_frozen_parts(self):
        model=PhaseClockDecoder({'channels':8,'hidden':16,'layers':1},phase_hidden=8)
        mel=torch.randn(1,40,80)-5
        magnitude=model.magnitude(mel)
        padded=F.pad(mel.transpose(1,2),(0,1),mode='replicate').transpose(1,2)
        real=torch.randn(1,40*256)*.02
        spectrum=torch.stft(real,1024,256,window=model.window,center=True,pad_mode='constant',return_complex=True)
        phase,_=model.phase(magnitude,padded)
        advance,_=continuity_losses(phase,spectrum.angle(),spectrum.abs())
        gradients=torch.autograd.grad(advance,tuple(model.phase.initial.parameters()),retain_graph=True)
        self.assertLess(float(sum(g.square().sum() for g in gradients).sqrt()),1e-6)
        evaluator=FixedEvaluator().eval()
        frozen={k:v.clone() for k,v in model.magnitude.state_dict().items()}
        critic_before={k:v.clone() for k,v in evaluator.state_dict().items()}
        initial_before=model.phase.initial.weight.detach().clone()
        optimizer=torch.optim.AdamW(model.phase.parameters(),lr=.0001)
        sample=(magnitude,padded,real,spectrum.angle(),spectrum.abs())
        loss,_=objective(model,sample,SpectralLoss(24000),random.Random(19),'perceptual',evaluator)
        loss.backward()
        self.assertGreater(float(model.phase.initial.weight.grad.norm()),1e-6)
        optimizer.step()
        self.assertFalse(torch.equal(initial_before,model.phase.initial.weight))
        for k,v in model.magnitude.state_dict().items():torch.testing.assert_close(v,frozen[k],atol=0,rtol=0)
        for k,v in evaluator.state_dict().items():torch.testing.assert_close(v,critic_before[k],atol=0,rtol=0)


if __name__=='__main__':unittest.main()
