import pytest
import torch
from collections import OrderedDict
from yuzu.ParameterMapper import MapToRealVector, MapEachLayerToMatrix, NoReshapeMap, MapEachLayerToVector


def __get_param_xy__(x=[], y=[]):
    for xx in x:
        for yy in y:
            yield (xx, yy)


def __get_param_xyz__(x=[], y=[], z=[]):
    for xx in x:
        for yy in y:
            for zz in z:
                yield (xx, yy, zz)


MAPPERCLASSES = [MapToRealVector, MapEachLayerToMatrix, NoReshapeMap, MapEachLayerToVector]
DTYPES = [torch.float32, torch.float64]

def test_map_creates_correct_vector():
    # Setup
    w_dict = OrderedDict({
        'layer1': torch.tensor([[1, 2], [3, 4]], dtype=torch.float32),
        'layer2': torch.tensor([5, 6, 7], dtype=torch.float32)
    })
    
    mapper = MapToRealVector(w_dict)
    
    # Act
    vector = mapper.map(w_dict)
    
    # Assert
    expected_vector = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.float32)
    assert torch.equal(vector, expected_vector), "Mapped vector is incorrect."
    
    # A second more devilish test
    w_dict = OrderedDict({
        'layer1': torch.tensor([[[[1]]], [[[2]]]], dtype=torch.float32),
        'layer2': torch.tensor([[3], [4]], dtype=torch.float32),
        'layer3': torch.tensor(5, dtype=torch.float32),
        'layer4': torch.tensor([ 6, 7], dtype=torch.float32)
    })
    
    mapper = MapToRealVector(w_dict)
    
    # Act
    vector = mapper.map(w_dict)
    
    # Assert
    expected_vector = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.float32)
    assert torch.equal(vector, expected_vector), "Mapped vector is incorrect."
    """ 
    # Assert mapping indices
    expected_mapping = OrderedDict([
        ('layer1', (0, 4,(2,2))),  # layer1 has 4 elements (2x2)
        ('layer2', (4, 7,(3,)))   # layer2 has 3 elements
    ])
    assert mapper.get_mapping() == expected_mapping, "Mapping indices are incorrect." """


@pytest.mark.parametrize('mapperClass,map_dtype,ref_dtype', __get_param_xyz__(
    x=MAPPERCLASSES,
    y=DTYPES,
    z=DTYPES,
))
def test_demap_reconstructs_original_dict(mapperClass, map_dtype, ref_dtype):
    # Setup
    w_dict = OrderedDict({
        'layer1': torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]], dtype=ref_dtype),
        'layer1.bias': torch.tensor([-1, 0], dtype=ref_dtype),
        'layer2': torch.tensor([13, 14, 15], dtype=ref_dtype),
        'layer2.bias': torch.tensor([0, 1], dtype=ref_dtype),
        'layer3': torch.tensor(100, dtype=ref_dtype)
    })

    mapper = mapperClass(w_dict)
    # Perform mapping with specified dtype
    vector = mapper.map(w_dict, dtype=map_dtype)

    if mapperClass == MapToRealVector:
        assert vector.dtype == map_dtype
    elif mapperClass == MapEachLayerToMatrix:
        for layer_key in vector:
            assert vector[layer_key].dtype == map_dtype

    # Act - demap with "ref" to restore original dtype
    reconstructed_dict = mapper.demap(vector, dtype="ref")

    # Assert
    assert len(reconstructed_dict) == len(w_dict), "Reconstructed dict length is incorrect."
    for layer_key in w_dict:
        assert torch.allclose(reconstructed_dict[layer_key], w_dict[layer_key]), f"Tensor for {layer_key} does not match the original."
        assert reconstructed_dict[layer_key].dtype == w_dict[layer_key].dtype

@pytest.mark.parametrize("mapperClass", MAPPERCLASSES)
def test_empty_w_dict(mapperClass):
    # Setup
    w_dict = OrderedDict()
    mapper = mapperClass(w_dict)
    
    vector = mapper.map(w_dict)
    mapping = mapper.get_mapping()
    
    assert len(mapping) == 0, "Mapping should be empty for empty w_dict."
    
    demapped_vector = mapper.demap(vector)

    assert len(demapped_vector) == 0

    w_dict["layer"] = torch.tensor(tuple())
    mapper = mapperClass(w_dict)
    
    # Act
    vector = mapper.map(w_dict)

    assert len(mapper.get_mapping()) == 1, "Mapping should be non-empty."

    demapped_vector = mapper.demap(vector)

    assert len(demapped_vector) == 1, "The empty tensor was not reconstructed."
    assert demapped_vector["layer"].shape == torch.Size([0])

@pytest.mark.parametrize('mapperClass,map_dtype,ref_dtype', __get_param_xyz__(
    x=MAPPERCLASSES,
    y=DTYPES,
    z=DTYPES,
))
def test_non_square_and_different_size_tensors(mapperClass, map_dtype, ref_dtype):
    # Setup
    w_dict = OrderedDict({
        'layer1': torch.tensor([1, 2, 3], dtype=ref_dtype),
        'layer2': torch.tensor([[4, 5], [6, 7], [8, 9]], dtype=ref_dtype),
        'layer3': torch.tensor(tuple(), dtype=ref_dtype)
    })

    mapper = mapperClass(w_dict)
    vector = mapper.map(w_dict, dtype=map_dtype)

    # Act
    reconstructed_dict = mapper.demap(vector, dtype="ref")

    # Assert
    assert len(reconstructed_dict) == len(w_dict), "Reconstructed dict length is incorrect for varied tensor shapes."
    for layer_key in w_dict:
        assert reconstructed_dict[layer_key].dtype == w_dict[layer_key].dtype
        assert torch.allclose(reconstructed_dict[layer_key], w_dict[layer_key]), f"Tensor for {layer_key} does not match the original."

@pytest.mark.parametrize('map_dtype,ref_dtype', __get_param_xy__(
    x=DTYPES,
    y=DTYPES,
))
def test_ensure_dimension_when_mapped_matrix(map_dtype, ref_dtype):
    w_dict = OrderedDict({
        'layer1': torch.tensor([1, 2, 3], dtype=ref_dtype),
        'layer2': torch.tensor([[4, 5], [6, 7]], dtype=ref_dtype),
        'layer4': torch.tensor([[[[8]]]], dtype=ref_dtype),
        'layer5': torch.tensor(9, dtype=ref_dtype)
    })

    mapper = MapEachLayerToMatrix(w_dict)
    dict_w_matrices = mapper.map(w_dict, dtype=map_dtype)
    for layer_key in dict_w_matrices:
        assert len(dict_w_matrices[layer_key].shape) == 2


@pytest.mark.parametrize('map_dtype,ref_dtype', __get_param_xy__(
    x=DTYPES,
    y=DTYPES,
))
def test_ensure_vector_is_vector(map_dtype, ref_dtype):
    w_dict = OrderedDict({
        'layer1': torch.tensor([1, 2, 3], dtype=ref_dtype),
        'layer2': torch.tensor([[4, 5], [6, 7]], dtype=ref_dtype),
        'layer4': torch.tensor([[[[8]]]], dtype=ref_dtype),
        'layer5': torch.tensor(9, dtype=ref_dtype)
    })

    mapper = MapToRealVector(w_dict)
    vector = mapper.map(w_dict, dtype=map_dtype)
    assert len(vector.shape) == 1


@pytest.mark.parametrize('mapperClass', MAPPERCLASSES)
def test_dtype_preservation_with_none(mapperClass):
    """Test that dtype=None preserves input dtype"""
    w_dict = OrderedDict({
        'layer1': torch.tensor([[1, 2], [3, 4]], dtype=torch.float32),
        'layer2': torch.tensor([5, 6, 7], dtype=torch.float32)
    })

    mapper = mapperClass(w_dict)
    vector = mapper.map(w_dict, dtype=None)  # Should preserve input dtype

    if mapperClass == MapToRealVector:
        assert vector.dtype == torch.float32
    else:
        for layer_key in vector:
            assert vector[layer_key].dtype == torch.float32


@pytest.mark.parametrize('mapperClass', MAPPERCLASSES)
def test_ref_resolution(mapperClass):
    """Test that dtype='ref' uses reference_dict dtype"""
    # Create reference with float64
    w_dict_ref = OrderedDict({
        'layer1': torch.tensor([[1, 2], [3, 4]], dtype=torch.float64),
        'layer2': torch.tensor([5, 6, 7], dtype=torch.float64)
    })

    # Create input with float32
    w_dict_input = OrderedDict({
        'layer1': torch.tensor([[10, 20], [30, 40]], dtype=torch.float32),
        'layer2': torch.tensor([50, 60, 70], dtype=torch.float32)
    })

    mapper = mapperClass(w_dict_ref)
    vector = mapper.map(w_dict_input, dtype="ref")  # Should use ref dtype (float64)

    if mapperClass == MapToRealVector:
        assert vector.dtype == torch.float64
    else:
        for layer_key in vector:
            assert vector[layer_key].dtype == torch.float64


@pytest.mark.parametrize('mapperClass', MAPPERCLASSES)
def test_explicit_dtype_device(mapperClass):
    """Test explicit dtype/device specification"""
    w_dict = OrderedDict({
        'layer1': torch.tensor([[1, 2], [3, 4]], dtype=torch.float32),
        'layer2': torch.tensor([5, 6, 7], dtype=torch.float32)
    })

    mapper = mapperClass(w_dict)
    vector = mapper.map(w_dict, dtype=torch.float64, device='cpu')

    if mapperClass == MapToRealVector:
        assert vector.dtype == torch.float64
        assert vector.device == torch.device('cpu')
    else:
        for layer_key in vector:
            assert vector[layer_key].dtype == torch.float64
            assert vector[layer_key].device == torch.device('cpu')


@pytest.mark.parametrize('mapperClass', MAPPERCLASSES)
def test_demap_with_ref_restores_original(mapperClass):
    """Test that demap with dtype='ref' restores original dtype/device"""
    w_dict = OrderedDict({
        'layer1': torch.tensor([[1, 2], [3, 4]], dtype=torch.float64),
        'layer2': torch.tensor([5, 6, 7], dtype=torch.float64)
    })

    mapper = mapperClass(w_dict)
    # Map to float32
    vector = mapper.map(w_dict, dtype=torch.float32)

    # Demap with "ref" should restore to float64
    reconstructed = mapper.demap(vector, dtype="ref", device="ref")

    for layer_key in w_dict:
        assert reconstructed[layer_key].dtype == torch.float64
        assert torch.allclose(reconstructed[layer_key], w_dict[layer_key].to(torch.float32).to(torch.float64))


"""
@pytest.mark.parametrize('mapperClass,mapped_dtype,ref_dtype', __get_param_xyz__(
    x = [MapToRealVector],
    y = DTYPES,
    z = DTYPES,
    ))
def test_get_mapping_consistency_vector(mapperClass,mapped_dtype,ref_dtype):
    # Setup
    w_dict = OrderedDict({
        'layer1': create_tensor([[[1, 2], [3, 4]],[[5, 6], [7, 8]],[[9, 10], [11, 12]]], dtype=ref_dtype),
        'layer1.bias' : create_tensor([-1,0], dtype=ref_dtype),
        'layer2': create_tensor([13, 14, 15], dtype=ref_dtype),
        'layer2.bias' : create_tensor([0,1], dtype=ref_dtype)
    })
    
    mapper = mapperClass(w_dict,mapped_dtype)
    mapper.map(w_dict)  # Populate the mapping
    
    # Act
    mapping = mapper.get_mapping()
    
    # Assert
    expected_mapping = OrderedDict([
        ('layer1', (0, 12,(3,2,2))),
        ('layer1.bias', (12, 14,(2,))),
        ('layer2', (14, 17,(3,))),
        ('layer2.bias', (17, 19,(2,))),
    ])
    assert mapping == expected_mapping, "Mapping consistency check failed."
 """
""" 
@pytest.mark.parametrize('mapped_dtype,ref_dtype', __get_param_xy__(
    x = DTYPES,
    y = DTYPES,
    ))
def test_dicts_mapping_layer(mapped_dtype,ref_dtype):
    # Setup
    w_dict = OrderedDict({
        'layer1': create_tensor([[[1, 2], [3, 4]],[[5, 6], [7, 8]],[[9, 10], [11, 12]]], dtype=ref_dtype),
        'layer1.bias' : create_tensor([-1,0], dtype=ref_dtype),
        'layer2': create_tensor([13, 14, 15], dtype=ref_dtype),
        'layer2.bias' : create_tensor([0,1], dtype=ref_dtype)
    })
    
    mapper = MapEachLayerToMatrixWBiasLayer(w_dict,mapped_dtype)
    vector = mapper.map(w_dict)  # Populate the mapping
    
    # Now there should be a layer1, layer2 and bias
    assert len(vector) == 3
    
    if isinstance(mapped_dtype, torch.dtype):
        a = torch
    else:
        a = np
    
    assert a.allclose(vector['layer1'],create_tensor([[1, 2, 3, 4],[5, 6, 7, 8],[9, 10, 11, 12]], dtype=mapped_dtype))
    assert a.allclose(vector['layer2'], create_tensor([[13], [14], [15]], dtype=mapped_dtype))
    assert a.allclose(vector['bias'], create_tensor([-1,0,0,1], dtype=mapped_dtype))


 """