"""Task entry point with the same warmup/cosine curve as openpi Pi05 LoRA."""
import math
from dataclasses import dataclass
from torch.optim.lr_scheduler import LambdaLR
from lerobot.optim.schedulers import LRSchedulerConfig

@LRSchedulerConfig.register_subclass('pi05_cosine')
@dataclass
class Pi05Cosine(LRSchedulerConfig):
    num_warmup_steps: int = 1000
    num_decay_steps: int = 100000
    peak_lr: float = 2.5e-5
    decay_lr: float = 2.5e-6

    def factor(self, step):
        if step < self.num_warmup_steps:
            start=1/(self.num_warmup_steps+1)
            return start+(1-start)*step/self.num_warmup_steps
        progress=min(max((step-self.num_warmup_steps)/(self.num_decay_steps-self.num_warmup_steps),0),1)
        return self.decay_lr/self.peak_lr+(1-self.decay_lr/self.peak_lr)*.5*(1+math.cos(math.pi*progress))

    def build(self, optimizer, num_training_steps):
        assert 0 < self.num_warmup_steps < self.num_decay_steps
        return LambdaLR(optimizer,self.factor)

if __name__=='__main__':
    from lerobot.scripts.lerobot_train import train
    train()
