import numpy as np
import pytest
from recursive_reasoning.metrics import trajectory_events, candidate_prefixes, paired_outcomes


def test_loss_recovery_is_not_terminal_loss_or_retention():
    # Case 0 recovers after losing an answer; case 1 loses it permanently;
    # case 2 never solves; case 3 remains correct at every observed update.
    e = np.array([[1,1,0,1],[0,0,0,1],[1,0,0,1]],bool)
    m = trajectory_events(e)
    assert m['any_loss'].tolist() == [True,True,False,False]
    assert m['terminal_loss'].tolist() == [False,True,False,False]
    assert m['retained_every_step'].tolist() == [False,False,False,True]
    assert m['first_step'].tolist() == [1,1,0,1]


def test_more_coverage_can_reduce_selected_accuracy_and_ties_use_first():
    e=np.array([[1,0],[0,1],[1,0]],bool)
    scores=np.array([[2.,1.],[2.,2.],[1.,0.]])
    r=candidate_prefixes(e,scores,(1,2))
    assert r['1']['covered']==2 and r['1']['selected']==2
    assert r['2']['covered']==3 and r['2']['selected']==0
    assert r['2']['uncovered']+r['2']['misselected']==3-r['2']['selected']


def test_gains_and_losses_do_not_disappear_in_net_accuracy():
    r=paired_outcomes([1,1,0,0],[1,0,1,0])
    assert r['difference_pp']==0 and r['changed']==2
    assert r['gained']==r['lost']==1


def test_invalid_residuals_are_rejected():
    with pytest.raises(ValueError):candidate_prefixes([[True]],[[np.nan]])
