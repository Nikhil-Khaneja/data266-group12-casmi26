import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "members", "nikhil", "kaggle", "nk03"))
import nk04_infer as m  # noqa: E402


class LoadWidths(unittest.TestCase):
    def test_width_and_depth_come_from_the_checkpoint(self):
        for width, depth in ((256, 4), (384, 4), (384, 6)):
            torch.manual_seed(0)
            net = m.PeakTransformer(2 * torch.pi / torch.logspace(-2, 3, m.N_FREQ), width, depth).eval()
            sd = dict(net.state_dict())
            sd["freq"] = net.freq.clone()
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "m.pt")
                torch.save(sd, p)
                loaded = m.load_model(p)
            self.assertEqual(loaded.peak[2].out_features, width)
            self.assertEqual(len(loaded.enc.layers), depth)
            x = np.random.RandomState(0).rand(5, m.DIM).astype(np.float32)
            x[:, m.K:2 * m.K] = np.sort(x[:, m.K:2 * m.K])[:, ::-1]
            with torch.no_grad():
                a, b = net(torch.from_numpy(x)).numpy(), loaded(torch.from_numpy(x)).numpy()
            np.testing.assert_allclose(a, b, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
