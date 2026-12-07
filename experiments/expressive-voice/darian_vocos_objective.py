"""Training-only Vocos objectives; no pretrained weights or generator changes.

The official group averages give 45*HTK log-amplitude mel L1 + G_MP/5
+ .1*G_MR/3 + FM_MP/5 + .1*FM_MR/3. Both optimizers use AdamW(.0005,
(.8,.9), .01) and the same 200-update linear learning-rate warmup.
"""
import hashlib
import inspect
from pathlib import Path
import torch
from torch import nn
import torchaudio
from vocos import discriminators, loss, modules


class CPUFFTDiscriminatorR(discriminators.DiscriminatorR):
    """Keep complex FFT on CPU while retaining autograd across device copies."""
    def spectrogram(self, x):
        bands=super().spectrogram(x.cpu())
        device=next(self.band_convs.parameters()).device
        return [band.to(device) for band in bands]


class VocosCritics(nn.Module):
    def __init__(self, device='cpu', periods=(2,3,5,7,11), fft_sizes=(2048,1024,512), channels=32):
        super().__init__()
        self.mp=discriminators.MultiPeriodDiscriminator(periods=periods).to(device)
        self.mr=discriminators.MultiResolutionDiscriminator.__new__(discriminators.MultiResolutionDiscriminator)
        nn.Module.__init__(self.mr)
        self.mr.discriminators=nn.ModuleList([CPUFFTDiscriminatorR(w,channels=channels) for w in fft_sizes])
        for critic in self.mr.discriminators:
            critic.band_convs.to(device);critic.conv_post.to(device)
        self.device=torch.device(device)
        self.discriminator_loss=loss.DiscriminatorLoss()
        self.generator_loss=loss.GeneratorLoss()
        self.feature_loss=loss.FeatureMatchingLoss()

    def forward(self, real, generated):
        return self.mp(real.to(self.device),generated.to(self.device)), self.mr(real,generated)

    def discriminator_terms(self, groups):
        terms={}
        for name,(real,fake,_,_) in zip(('mp','mr'),groups):
            total,items,_=self.discriminator_loss(real,fake)
            terms['discriminator_'+name]=total/len(items)
        return sum(value*(.1 if key.endswith('_mr') else 1.) for key,value in terms.items()),terms

    def generator_terms(self, groups):
        terms={}
        for name,(_,fake,real_maps,fake_maps) in zip(('mp','mr'),groups):
            total,items=self.generator_loss(fake)
            terms['adversarial_'+name]=total/len(items)
            terms['feature_matching_'+name]=self.feature_loss(real_maps,fake_maps)/len(real_maps)
        return sum(value*(.1 if key.endswith('_mr') else 1.) for key,value in terms.items()),terms


def native_mel_loss():
    return loss.MelSpecReconstructionLoss(sample_rate=24000,n_fft=1024,hop_length=256,n_mels=100).cpu()


def provenance(config_path):
    files={'native_objective':__file__,'vocos_discriminators':inspect.getfile(discriminators),
           'vocos_loss':inspect.getfile(loss),'vocos_modules':inspect.getfile(modules),
           'vocos_config':config_path}
    return {**{name+'_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest() for name,path in files.items()},
            'torchaudio_version':torchaudio.__version__}


def gradient_diagnostics(model, reconstruction, gan=None):
    parameters=tuple(p for p in model.parameters() if p.requires_grad)
    rec=torch.autograd.grad(reconstruction,parameters,retain_graph=True,allow_unused=True)
    adv=(torch.autograd.grad(gan,parameters,retain_graph=True,allow_unused=True) if gan is not None
         else tuple(None for _ in parameters))
    def norm(values):
        return sum((v.detach().square().sum() for v in values if v is not None),parameters[0].new_zeros(())).sqrt()
    r,g=norm(rec),norm(adv)
    dot=sum((a.detach().mul(b.detach()).sum() for a,b in zip(rec,adv) if a is not None and b is not None),parameters[0].new_zeros(()))
    terms=dict(reconstruction_parameter_grad_norm=float(r),gan_parameter_grad_norm=float(g),
               gan_parameter_gradient_cosine=float(dot/(r*g).clamp_min(1e-12)))
    bins=model.fft//2+1
    for name,rows in (('magnitude',slice(None,bins)),('phase',slice(bins,None))):
        for label,grads in (('reconstruction',rec),('gan',adv)):
            head=[grad[rows] for parameter,grad in zip(parameters,grads)
                  if (parameter is model.output.weight or parameter is model.output.bias) and grad is not None]
            terms[f'{label}_{name}_head_grad_norm']=float(norm(head))
    if not all(torch.isfinite(torch.tensor(value)) for value in terms.values()):
        raise FloatingPointError('Non-finite native objective diagnostics')
    return terms
