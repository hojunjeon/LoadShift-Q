"""Wall-clock cooling pauses; simulation dt and PPO batches are unchanged."""
import math
import time


class GpuPacer:
    def __init__(self,profile):
        self.mode=profile.get('mode','normal')
        duty=profile.get('gpu_duty_cycle',1.)
        if self.mode not in ('normal','quiet') or isinstance(duty,bool) or not isinstance(duty,(int,float)) or not math.isfinite(duty) or not 0<duty<=1:
            raise ValueError('runtime mode must be normal/quiet with a finite duty cycle in (0,1]')
        self.duty=float(duty) if self.mode=='quiet' else 1.

    def pause(self,started):
        # ponytail: one-second pause ceiling keeps GUI responsive during rare costly resets; not a hardware watt cap.
        idle=min(1.,max(0.,time.monotonic()-started)*(1./self.duty-1.))
        if idle:time.sleep(idle)
        return idle
