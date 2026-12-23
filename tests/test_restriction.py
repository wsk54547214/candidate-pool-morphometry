import pytest
import numpy as np
from poolstudy.automated_selection import assess,example

def test_closure():
    a=example()
    assert a==example()
    assert a["net"]==pytest.approx(a["capacity"]+a["selection"]+a["reference_shift"])
    assert a["sys_minus_max_Rplus"]==pytest.approx(a["sys_Rplus"]-a["max_Rplus"])

def test_same_target():
    a=assess(np.arange(16).reshape(8,2),np.arange(8),np.ones(8),np.arange(32),np.ones(32),4,repeats=3,controls=2)
    assert a["reference_shift"]==0

@pytest.mark.parametrize("n,r",[(7,32),(8,31)])
def test_qualification(n,r):
    with pytest.raises(ValueError,match="Insufficient"):
        assess(np.zeros((n,2)),np.ones(n),np.ones(n),np.ones(r),np.ones(r),4)

def test_frozen():
    from poolstudy.cli import extension
    assert extension("S13D").shape[0]==96
    with pytest.raises(ValueError): extension("missing")

