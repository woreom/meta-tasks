import torch
import torch.nn as nn

from interface_test import cost as K
from interface_test import models as M


def test_mac_counter_on_known_layers():
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.Flatten(), nn.Linear(8 * 4 * 4, 10))
    assert K.macs(net, torch.zeros(1, 3, 4, 4)) == 3 * 8 * 9 * 16 + 8 * 16 * 10


def test_transposed_convolution_is_counted():
    net = nn.ConvTranspose2d(4, 2, 3, stride=2, padding=1, output_padding=1, bias=False)
    # every input position is multiplied by a k*k*out kernel
    assert K.macs(net, torch.zeros(1, 4, 5, 5)) == 4 * 2 * 9 * 25


def test_resnet18_encoder_and_decoder_sizes():
    enc = M.build_encoder("resnet18", seed=0)
    dec = M.build_decoder("resnet18", seed=0)
    assert K.params(enc) == 11176512 and K.params(dec) == 11180736
