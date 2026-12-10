import pytest
import torch
from collections import OrderedDict
from yuzu.ParameterMapper import MapToRealVector, MapEachLayerToMatrix, MapEachLayerToVector

def test_map_creates_correct_vector():
    # Setup
    w_dict = OrderedDict({
        'layer1': torch.tensor([[1, 2], [3, 4]], dtype=torch.float32),
        'layer2': torch.tensor([5, 6, 7], dtype=torch.float32)
    })
    w_prev = OrderedDict({
        'layer1': -torch.tensor([[1, 2], [3, 4]], dtype=torch.float32),
        'layer2': -torch.tensor([5, 6, 7], dtype=torch.float32)
    })
    
    mapper = MapToRealVector(w_dict)
    
    # Act
    vector = mapper.map_diff(w_dict,w_prev)
    
    # Assert
    expected_vector = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.float32)*2
    assert torch.equal(vector, expected_vector), "Mapped vector is incorrect."
    

testdata = [
    (MapToRealVector, torch.float32),
    (MapToRealVector, torch.float64),
    (MapEachLayerToMatrix, torch.float32),
    (MapEachLayerToMatrix, torch.float64),
    (MapEachLayerToVector, torch.float32),
    (MapEachLayerToVector, torch.float64),
]


@pytest.mark.parametrize("mapperClass, map_dtype", testdata)
def test_demap_reconstructs_original_dict(mapperClass, map_dtype):
    # Setup
    w_dict = OrderedDict({
        'layer1': torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]], dtype=torch.float32),
        'layer1.bias': torch.tensor([-1, 0], dtype=torch.float32),
        'layer2': torch.tensor([13, 14, 15], dtype=torch.float32),
        'layer2.bias': torch.tensor([0, 1], dtype=torch.float32)
    })
    w_prev = OrderedDict({
        'layer1': -torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]], dtype=torch.float32),
        'layer1.bias': -torch.tensor([-1, 0], dtype=torch.float32),
        'layer2': -torch.tensor([13, 14, 15], dtype=torch.float32),
        'layer2.bias': -torch.tensor([0, 1], dtype=torch.float32)
    })
    mapper = mapperClass(w_dict)
    vector = mapper.map_diff(w_dict, w_prev, dtype=map_dtype)  # Perform mapping with specified dtype

    if mapperClass == MapToRealVector:
        assert vector.dtype == map_dtype
    elif mapperClass == MapEachLayerToMatrix:
        for layer_key in vector:
            assert vector[layer_key].dtype == map_dtype

    # Act - demap_diff with "ref" to restore original dtype
    reconstructed_dict = mapper.demap_diff(vector, w_prev, dtype="ref")

    # Assert
    assert len(reconstructed_dict) == len(w_dict), "Reconstructed dict length is incorrect."
    for layer_key in w_dict:
        assert torch.equal(reconstructed_dict[layer_key], w_dict[layer_key]), f"Tensor for {layer_key} does not match the original."


@pytest.mark.parametrize("mapperClass, map_dtype", testdata)
def test_empty_w_dict(mapperClass, map_dtype):
    # Setup
    w_dict = OrderedDict()
    w_prev = OrderedDict()
    mapper = mapperClass(w_dict)

    # Act
    vector = mapper.map_diff(w_dict, w_prev, dtype=map_dtype)
    mapping = mapper.get_mapping()

    # Assert
    # assert vector.numel() == 0, "Vector should be empty for empty w_dict."
    assert mapping == OrderedDict([]), "Mapping should be empty for empty w_dict."

def test_non_square_and_different_size_tensors():
    # Setup
    w_dict = OrderedDict({
        'layer1': torch.tensor([1, 2, 3], dtype=torch.float32),
        'layer2': torch.tensor([[4, 5], [6, 7], [8, 9]], dtype=torch.float32)
    })
    w_prev = OrderedDict({
        'layer1': -torch.tensor([1, 2, 3], dtype=torch.float32),
        'layer2': -torch.tensor([[4, 5], [6, 7], [8, 9]], dtype=torch.float32)
    })

    mapper = MapToRealVector(w_dict)
    vector = mapper.map_diff(w_dict, w_prev)

    # Act
    reconstructed_dict = mapper.demap_diff(vector, w_prev)

    # Assert
    assert len(reconstructed_dict) == len(w_dict), "Reconstructed dict length is incorrect for varied tensor shapes."
    for layer_key in w_dict:
        assert torch.equal(reconstructed_dict[layer_key], w_dict[layer_key]), f"Tensor for {layer_key} does not match the original."


def test_demap_reconstructs_zero_sums():
    # Setup
    w_dict = OrderedDict({
        'layer1': torch.tensor([[1, 2], [3, 4]], dtype=torch.float32),
        'layer2': torch.tensor([5, 6, 7], dtype=torch.float32)
    })

    mapper = MapToRealVector(w_dict)
    vector = mapper.map_diff(w_dict, w_dict)  # Perform mapping to initialize self._mapping

    # Act
    reconstructed_dict = mapper.demap_diff(vector, w_dict)

    # Assert
    assert len(reconstructed_dict) == len(w_dict), "Reconstructed dict length is incorrect."
    for layer_key in w_dict:
        assert torch.equal(reconstructed_dict[layer_key], w_dict[layer_key]), f"Tensor for {layer_key} does not match the original."

        
""" 
def test_dicts_mapping_layer():
    # Setup
    w_dict = OrderedDict({
        'layer1': torch.tensor([[[1, 2], [3, 4]],[[5, 6], [7, 8]],[[9, 10], [11, 12]]], dtype=torch.float32),
        'layer1.bias' : torch.tensor([-1,0], dtype=torch.float32),
        'layer2': torch.tensor([13, 14, 15], dtype=torch.float32),
        'layer2.bias' : torch.tensor([0,1], dtype=torch.float32)
    })
    w_prev = OrderedDict({
        'layer1': -torch.tensor([[[1, 2], [3, 4]],[[5, 6], [7, 8]],[[9, 10], [11, 12]]], dtype=torch.float32),
        'layer1.bias' : -torch.tensor([-1,0], dtype=torch.float32),
        'layer2': -torch.tensor([13, 14, 15], dtype=torch.float32),
        'layer2.bias' : -torch.tensor([0,1], dtype=torch.float32)
    })
    
    mapper = MapEachLayerToMatrixWBiasLayer(w_dict)
    vector = mapper.map_diff(w_dict,w_prev)  # Populate the mapping
    
    # Now there should be a layer1, layer2 and bias
    assert len(vector) == 3

    assert torch.all(vector['layer1'] == 2*torch.tensor([[1, 2, 3, 4],[5, 6, 7, 8],[9, 10, 11, 12]], dtype=torch.float32))
    assert torch.all(vector['layer2'] == 2*torch.tensor([[13], [14], [15]], dtype=torch.float32))
    assert torch.all(vector['bias'] == 2*torch.tensor([-1,0,0,1], dtype=torch.float32))
    
    
    w_prev = OrderedDict({
        'layer1': torch.tensor([[[1, 2], [3, 4]],[[5, 6], [7, 8]],[[9, 10], [11, 12]]], dtype=torch.float32),
        'layer1.bias' : torch.tensor([-1,0], dtype=torch.float32),
        'layer2': torch.tensor([13, 14, 15], dtype=torch.float32),
        'layer2.bias' : torch.tensor([0,1], dtype=torch.float32)
    })
    vector = mapper.map_diff(w_dict,w_prev)  # Populate the mapping

    assert torch.all(vector['layer1'] == 0*torch.tensor([[1, 2, 3, 4],[5, 6, 7, 8],[9, 10, 11, 12]], dtype=torch.float32))
    assert torch.all(vector['layer2'] == 0*torch.tensor([[13], [14], [15]], dtype=torch.float32))
    assert torch.all(vector['bias'] == 0*torch.tensor([-1,0,0,1], dtype=torch.float32))
     """

