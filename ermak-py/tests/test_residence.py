import math
import pytest
import ermak

def test_marked_horizon():
    a=ermak.escape_observations(3.0,1.0,0.0,0.5,1,32,7)
    b=ermak.escape_observations(0.0,1e-9,1.0,0.5,1,32,7)
    assert a==[(1,False)]*32
    assert b==[(1,True)]*32
    summary=ermak.residence_summary(3.0,1.0,0.0,0.5,1,32,7)
    assert summary==dict(escaped=0,censored=32,horizon=0.5,restricted_mean=0.5)
    assert ermak.mean_residence_time(3.0,1.0,0.0,0.5,1,32,7)==0.5

def test_radial_mfpt_and_log_binding():
    assert math.exp(ermak.log_radial_mfpt(0.,2.,0.5))==pytest.approx(4/3,rel=1e-14)
    assert ermak.log_radial_mfpt(1000.,2.,0.5,n=10000)==pytest.approx(985.1881651179515,abs=1e-6)
    g=ermak.binding_free_energy(1.,1000.,1.,1.,10000)
    assert math.isfinite(g) and g==pytest.approx(-989.735628711077,abs=1e-6)
    assert ermak.binding_free_energy(2.,1000.,1.,1.,10000)-g==pytest.approx(-math.log(8),abs=1e-11)

def test_invalid_admission():
    with pytest.raises(ValueError): ermak.mean_residence_time(0.,1.,1.,0.,10,10)
    with pytest.raises(ValueError): ermak.log_radial_mfpt(0.,1.,0.)
    with pytest.raises(ValueError): ermak.binding_free_energy(0.,1.,1.)
