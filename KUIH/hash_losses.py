import torch
import torch.nn.functional as F


def _positive_ce(logits, positives):
    counts=positives.sum(dim=1)
    valid=(counts>0)&(counts<logits.shape[1])
    if not bool(valid.any()):
        return logits.sum()*0.0
    logp=F.log_softmax(logits[valid],dim=1)
    p=positives[valid].to(logp.dtype)
    p=p/p.sum(dim=1,keepdim=True)
    return -(p*logp).sum(dim=1).mean()


def bidirectional_multilabel_contrastive_loss(out,labels,temperature=0.07,space='hash'):
    if temperature<=0 or space not in ('hash','projection'):
        raise ValueError('Invalid temperature or representation space')
    kv,kt=('h_image','h_text') if space=='hash' else ('u_image','u_text')
    v,t=out[kv],out[kt]
    if v.ndim!=2 or v.shape!=t.shape or labels.ndim!=2 or labels.shape[0]!=v.shape[0]:
        raise ValueError('Batch mismatch')
    logits=F.normalize(v.float(),dim=1)@F.normalize(t.float(),dim=1).T/temperature
    pos=(labels@labels.T)>0
    return 0.5*(_positive_ce(logits,pos)+_positive_ce(logits.T,pos.T))


def pairwise_hash_loss(out, labels):


    hi, ht = out['h_image'], out['h_text']
    if hi.ndim != 2 or ht.shape != hi.shape or labels.ndim != 2 or labels.shape[0] != hi.shape[0]:
        raise ValueError('Hash and training-label batch shape mismatch')
    theta = 0.5 * (hi @ ht.T)
    positive = ((labels @ labels.T) > 0).to(theta.dtype)
    return (F.softplus(theta) - positive * theta).mean()
