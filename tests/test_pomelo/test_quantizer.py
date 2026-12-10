import pytest
from pomelo import UniformQuantizer, UniformDataDependentQuantizer, StochasticQuantizer
import numpy as np

def test_data_uniform():
    Q = UniformQuantizer(number_of_levels=5, level_min=-1, level_max=1)
    assert np.allclose(Q.levels, np.array([-1.0,-0.5, 0.0, 0.5, 1.0]))
    assert np.allclose(Q.edges, np.array([-0.75,-0.25, 0.25, 0.75]))
    data = np.array([-1.1,-0.6,0.1,0.6,1.1])
    assert np.allclose(Q.compress(data), np.array([-1.0, -0.5, 0.0, 0.5, 1.0]))
    assert np.allclose(Q.compress(data+2), np.array([1.0, 1.0, 1.0, 1.0, 1.0]))
    
    # Shit the quantizer to ensure it works regarding of data_min and data_max
    Q = UniformQuantizer(number_of_levels=5, level_min=-1.+2, level_max=1.+2)
    assert np.allclose(Q.levels, np.array([1.0,1.5, 2.0, 2.5, 3.0]))
    assert np.allclose(Q.compress(data), np.array([1.0, 1.0, 1.0, 1.0, 1.0]))
    assert np.allclose(Q.compress(data+2), np.array([1.0, 1.5, 2.0, 2.5, 3.0]))


def test_data_dynamic():
    Q = UniformDataDependentQuantizer(number_of_levels=5)
    data = np.array([-1.25,-1.1,-0.6,0.1,0.6,1.1,1.25])
    compressed = Q.compress(data)
    assert np.allclose(Q.levels, np.array([-1.0,-0.5, 0.0, 0.5, 1.0]))
    assert np.allclose(Q.edges, np.array([-0.75,-0.25, 0.25, 0.75]))
    assert np.allclose(compressed, np.array([-1.0,-1.0, -0.5, 0.0, 0.5, 1.0, 1.0]))

    # Shit it a little
    compressed = Q.compress(data+10)
    assert np.allclose(Q.levels, np.array([-1.0,-0.5, 0.0, 0.5, 1.0])+10)
    assert np.allclose(Q.edges, np.array([-0.75,-0.25, 0.25, 0.75])+10)
    assert np.allclose(compressed, np.array([-1.0,-1.0, -0.5, 0.0, 0.5, 1.0, 1.0])+10)

    # Shit it
    
    # Enforec symetry and make sure it behaves
    Qsym = UniformDataDependentQuantizer(number_of_levels=5, force_symmetric=True)
    compressed = Q.compress(data)
    assert np.allclose(Q.levels, np.array([-1.0,-0.5, 0.0, 0.5, 1.0]))
    assert np.allclose(compressed, np.array([-1.0,-1.0, -0.5, 0.0, 0.5, 1.0, 1.0]))
    # Shift the data a little bit 
    compressed = Qsym.compress(data+1.25)
    assert np.allclose(Qsym.levels, np.array([-1.0,-0.5, 0.0, 0.5, 1.0])*2)
    assert np.allclose(compressed, np.array([0.0,0.0, 1.0, 1.0, 2.0, 2.0 ,2.0]))

def test_stochastic():
    mc = 100000
    for num in [3,5,7]:
        Q = StochasticQuantizer(num)
        data = np.array([-1,-0.6,-0.4,0,0.4,0.6,1])
        c = np.zeros_like(data)
        for _ in range(mc):
            c += Q.compress(data)
        c /=mc
        # This is not very precise since it is stochastic...
        assert np.allclose(data,c,atol=1e-2)


def test_entropy():
    Q = UniformDataDependentQuantizer(number_of_levels=5)
    data = np.array([-1.25,1.25])

    assert np.allclose(Q.compute_entropy(Q.compress(data)), 1)
    data = np.array([-1.25,1.1,1.25])
    assert np.allclose(Q.compute_entropy(Q.compress(data)), 0.9182958340544896)
    
    data = np.array([-1.25,0.5,-0.5,1.25])
    assert np.allclose(Q.compute_entropy(Q.compress(data)), 2)

def test_midrise_uniform():
    # An even number of levels puts an edge, not a level, at the center.
    Q = UniformQuantizer(number_of_levels=4, level_min=-1, level_max=1)
    assert np.allclose(Q.levels, np.array([-1.0, -1/3, 1/3, 1.0]))
    assert np.allclose(Q.edges, np.array([-2/3, 0.0, 2/3]))
    data = np.array([-0.9, -0.1, 0.1, 0.9])
    assert np.allclose(Q.compress(data), np.array([-1.0, -1/3, 1/3, 1.0]))

def test_midrise_data_dynamic():
    Q = UniformDataDependentQuantizer(number_of_levels=4)
    data = np.array([-1.0, -0.4, 0.4, 1.0])
    compressed = Q.compress(data)
    assert np.allclose(Q.levels, np.array([-0.75, -0.25, 0.25, 0.75]))
    assert np.allclose(Q.edges, np.array([-0.5, 0.0, 0.5]))
    assert np.allclose(compressed, np.array([-0.75, -0.25, 0.25, 0.75]))

def test_midrise_stochastic():
    Q = StochasticQuantizer(number_of_levels=4)
    compressed = Q.compress(np.linspace(-1.0, 1.0, 101))
    assert np.allclose(Q.levels, np.array([-1.0, -1/3, 1/3, 1.0]))
    assert np.all(np.isin(compressed, Q.levels))

def test_two_levels():
    Q = UniformQuantizer(number_of_levels=2, level_min=-1, level_max=1)
    assert np.allclose(Q.levels, np.array([-1.0, 1.0]))
    assert np.allclose(Q.edges, np.array([0.0]))
    assert np.allclose(Q.compress(np.array([-0.9, -0.1, 0.1, 0.9])), np.array([-1.0, -1.0, 1.0, 1.0]))

    Q = UniformDataDependentQuantizer(number_of_levels=2, force_symmetric=True)
    compressed = Q.compress(np.array([-1.0, -0.2, 0.3, 0.8]))
    assert np.allclose(Q.levels, np.array([-0.5, 0.5]))
    assert np.allclose(compressed, np.array([-0.5, -0.5, 0.5, 0.5]))

def test_two_level_stochastic_is_unbiased():
    np.random.seed(0)
    Q = StochasticQuantizer(number_of_levels=2, force_symmetric=True)
    data = np.array([-0.9, -0.2, 0.3, 1.0])
    mean = np.mean([Q.compress(data) for _ in range(20000)], axis=0)
    assert np.allclose(Q.levels, np.array([-1.0, 1.0]))
    assert np.allclose(mean, data, atol=0.03)

def test_one_level():
    # The single level is the middle of the range, of the given levels or of the data.
    Q = UniformQuantizer(number_of_levels=1, level_min=-1, level_max=3)
    assert np.allclose(Q.levels, np.array([1.0]))
    assert Q.number_of_edges == 0
    assert np.allclose(Q.compress(np.array([-5.0, 0.0, 5.0])), np.array([1.0, 1.0, 1.0]))

    data = np.array([-1.0, 0.0, 3.0])
    assert np.allclose(UniformDataDependentQuantizer(number_of_levels=1).compress(data), 1.0)
    assert np.allclose(UniformDataDependentQuantizer(number_of_levels=1, force_symmetric=True).compress(data), 0.0)

@pytest.mark.parametrize("make_quantizer, minimum", [
    (lambda n: UniformQuantizer(n, -1.0, 1.0), 1),
    (lambda n: UniformDataDependentQuantizer(n), 1),
    (lambda n: StochasticQuantizer(n), 2),
])
def test_too_few_levels_are_rejected(make_quantizer, minimum):
    with pytest.raises(ValueError, match=f"needs at least {minimum} level"):
        make_quantizer(minimum - 1)
