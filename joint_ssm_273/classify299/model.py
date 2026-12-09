"""298 variable projection with one calibrated, time-invariant slot bias per edge."""
import torch

from classify298.model import RoutedMemory


class HistoryCalibratedMemory(RoutedMemory):
    def __init__(self, native, groups, evidence):
        super().__init__(native,groups,"learned")
        expected=sorted({tuple(e) for group in groups for e in group})
        ordered_groups=lambda collection: [sorted(map(tuple,g)) for g in collection]
        if (ordered_groups(evidence["groups"])!=ordered_groups(groups)
                or [tuple(e) for e in evidence["pairs"]]!=expected):
            raise ValueError("TRAIN evidence and memory groups disagree")
        score=torch.as_tensor(evidence["log_gain"],dtype=self.start.dtype)
        if score.shape!=(len(expected),len(groups)) or not torch.isfinite(score).all():
            raise ValueError("Invalid edge/slot evidence")
        i,j=torch.tensor(expected).T
        i,j=torch.searchsorted(self.ids,i.contiguous()),torch.searchsorted(self.ids,j.contiguous())
        offset=torch.zeros_like(self.hard_route)
        offset[:,i,j]=offset[:,j,i]=score.T
        self.register_buffer("memory_evidence",offset)

    def routing(self):
        if self.mode!="learned":
            return super().routing()
        scores=self.variable_score
        endpoint=(scores[:,None,:]+scores[None,:,:]).permute(2,0,1)
        return (endpoint+self.memory_evidence).softmax(0)*self.support
