#!/usr/bin/env python3
"""Frozen official KataGo Transformer decisions, with full-history Japanese inputs."""
import hashlib,json,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

CHECKPOINT_SHA256='1568293a552837ce173de9bf99bb1b29892049755c88dedf87b63f070bd249e3'
SOURCE_COMMIT='5246793f77b480dee91a3b92902d1a9b92860bd0'
METADATA_SHA256=hashlib.sha256(json.dumps({'metadata_encoder':False,'input_meta':None},sort_keys=True).encode()).hexdigest()
SAMPLES=16
WIDTH=1155

@lru_cache(maxsize=2)
def modules(source):
    source=str(Path(source).resolve())
    if source not in sys.path:sys.path.insert(0,source)
    from katago.game.board import Board
    from katago.game.features import Features
    from katago.game.gamestate import GameState
    from katago.train.model_pytorch import ExtraOutputs
    from katago.train.load_model import load_model
    return Board,Features,GameState,ExtraOutputs,load_model

def load_teacher(checkpoint,source,device):
    with Path(checkpoint).open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    assert h==CHECKPOINT_SHA256
    _,_,_,_,load=modules(str(source));base,net,_=load(str(checkpoint),True,device,pos_len=19);del base
    assert net.config['trunk_num_channels']==384 and len(net.blocks)==10 and net.metadata_encoder is None
    net.eval()
    for p in net.parameters():p.requires_grad_(False)
    return net,net.config

def selected_turns(moves,target):
    eligible=np.flatnonzero(((moves>>15)==target)&((moves&32767)<361))[:400]
    n=min(len(eligible),16);index=np.arange(n) if len(eligible)<=16 else np.r_[np.arange(4),np.linspace(4,len(eligible)-1,12).astype(int)]
    return eligible[index],index.astype(np.int16)

def legal_actions(state,features):
    assert state.rules['koRule']=='KO_SIMPLE' and not state.rules['multiStoneSuicideLegal'] and state.rules['encorePhase']==0
    b=state.board
    return np.asarray([True if p==361 else b.would_be_legal(b.pla,features.tensor_pos_to_loc(p,b)) and
                       not b.would_be_suicide(b.pla,features.tensor_pos_to_loc(p,b)) for p in range(362)],bool)

def game_inputs(moves,target,hd,config,source):
    Board,Features,GameState,_,_=modules(str(source));assert target in (0,1) and hd in (0,1)
    chosen,own=selected_turns(moves,target);n=len(chosen);assert n>0
    rules=GameState.RULES_JAPANESE.copy();rules['whiteKomi']=6.5 if hd==0 else 0.
    state=GameState(19,rules);features=Features(config,19)
    spatial=np.zeros((16,22,19,19),np.float32);glob=np.zeros((16,19),np.float32)
    action=np.zeros(16,np.int64);legal=np.zeros((16,362),bool);legal[:,361]=True
    idx=np.zeros(16,np.int16);idx[:n]=own;seen=0
    for turn,m in enumerate(moves):
        colour,point=int(m)>>15,int(m)&32767;pla=Board.WHITE if colour else Board.BLACK
        assert state.board.pla==pla and point<=361
        x,y=divmod(point,19);loc=Board.PASS_LOC if point==361 else state.board.loc(x,18-y)
        assert state.board.would_be_legal(pla,loc) and (point==361 or not state.board.would_be_suicide(pla,loc))
        if turn==chosen[seen]:
            assert colour==target and point<361
            sp,gl=state.get_input_features(features);ac=features.loc_to_tensor_pos(loc,state.board)
            assert sp.shape==(1,22,19,19) and gl.shape==(1,19) and ac==(18-y)*19+x
            spatial[seen],glob[seen],action[seen],legal[seen]=sp[0],gl[0],ac,legal_actions(state,features)
            assert legal[seen,ac];seen+=1
            if seen==n:break
        state.play(pla,loc)
    assert seen==n
    return spatial,glob,action,legal,idx,np.int16(n)

def decision_features(model,spatial,glob,actions,legal,source,return_policy=False):
    _,_,_,ExtraOutputs,_=modules(str(source));capture=ExtraOutputs(['trunkfinal'])
    output=model(spatial,glob,extra_outputs=capture);trunk=capture.returned['trunkfinal'].float();logits=output[0][0][:,0,:].float()
    assert trunk.shape[1:]==(384,19,19) and logits.shape[1]==362
    assert bool(legal.gather(1,actions[:,None]).all()) and bool(legal[:,361].all())
    logp=F.log_softmax(logits.masked_fill(~legal,-torch.inf),dim=1);prob=logp.exp()
    flat=trunk.flatten(2);observed=flat.gather(2,actions[:,None,None].expand(-1,384,1)).squeeze(2)
    expected=(flat*prob[:,None,:361]).sum(2);mask=spatial[:,:1]
    global_vector=(trunk*mask).sum((2,3))/mask.sum((2,3)).clamp(min=1)
    entropy=-(prob*logp.masked_fill(~legal,0.)).sum(1)
    stats=torch.stack([logp.gather(1,actions[:,None])[:,0]/4.,entropy/4.,prob[:,361]],dim=1)
    result=torch.cat([global_vector,observed,observed-expected,stats],dim=1)
    assert result.shape==(len(actions),1155) and torch.isfinite(result).all()
    return (result,prob) if return_policy else result
