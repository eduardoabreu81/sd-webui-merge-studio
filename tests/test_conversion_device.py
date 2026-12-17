"""Layers are quantized on the GPU one at a time, come back to where the model is, and fall back to the CPU."""

import importlib
import sys
import unittest
from unittest import mock

import torch
from torch import nn

import merge_studio


def import_quant_utils():
    """The real module on stand-ins for Forge's backend, leaving no trace."""
    names = ("backend", "backend.args", "backend.operations_mixed_precision", "backend.quant_ops")
    forge = {n: mock.MagicMock(name=n) for n in names}
    forge["backend.quant_ops"].QuantizedTensor = type("QuantizedTensor", (), {})
    kept = merge_studio.__dict__.get("quant_utils")
    with mock.patch.dict(sys.modules, forge):
        sys.modules.pop("merge_studio.quant_utils", None)
        module = importlib.import_module("merge_studio.quant_utils")
    if kept is None:
        merge_studio.__dict__.pop("quant_utils", None)
    else:
        merge_studio.quant_utils = kept
    return module


GPU = torch.device("meta")  # a device that is not the CPU, on a machine without a GPU


class ConversionDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.utils = import_quant_utils()

    def convert(self, fails_on=(), output_format="int8_tensorwise"):
        """Runs one layer through, with a quantizer that only records where it was asked to work."""
        layer, used = nn.Linear(4, 4, bias=False), []

        def quantize(module, weight, target_format=None, quant_input_dtype=None):
            used.append(weight.device.type)
            if weight.device.type in fails_on:
                raise torch.OutOfMemoryError("no room")
            module.weight = nn.Parameter(torch.zeros(4, 4), requires_grad=False)

        with mock.patch.object(self.utils, "set_module_weight", quantize):
            on_gpu = self.utils._convert_layer(layer, output_format, torch.bfloat16, GPU)
        return on_gpu, used, layer.weight.device.type

    def test_the_layer_is_done_on_the_gpu_and_comes_back(self):
        self.assertEqual(self.convert(), (True, ["meta"], "cpu"))

    def test_a_layer_the_gpu_cannot_do_is_done_on_the_cpu(self):
        self.assertEqual(self.convert(fails_on=("meta",)), (False, ["meta", "cpu"], "cpu"))

    def test_an_error_of_the_layer_itself_is_not_hidden(self):
        with self.assertRaises(RuntimeError):
            self.convert(fails_on=("meta", "cpu"))

    def test_plain_formats_have_nothing_to_compute(self):
        self.assertEqual(self.convert(output_format="bf16")[1], ["cpu"])

    def test_who_decides(self):
        cuda, cpu = torch.device("cuda"), torch.device("cpu")
        self.assertEqual(self.utils.conversion_device("auto", cuda), cuda)
        self.assertEqual(self.utils.conversion_device("gpu", cuda), cuda)
        self.assertIsNone(self.utils.conversion_device("cpu", cuda))
        self.assertIsNone(self.utils.conversion_device("auto", cpu))


if __name__ == "__main__":
    unittest.main()
