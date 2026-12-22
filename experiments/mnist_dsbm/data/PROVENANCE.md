# Offline MNIST data provenance

## Source and byte identity

The dataset is excluded from this repository. Local copies restored by the [setup script](../../../README.md#mnist-data-setup) match the two arrays supplied by the
`mnist_sb_light.zip` handoff. No external model weights, scaler, or upstream
implementation files were copied into the new DSBM training package.

Source archive SHA256:

```text
35dbc130e20dab98b11dff0173ce1a794f37080800f2dd86eef5a36e15f3dfb4  mnist_sb_light.zip
```

Source handoff `README.md` SHA256:

```text
275fa414aa845c3f699ef583b0945126083b9a757d92b3043a55b34652075cb9  README.md
```

Copied file SHA256 values (verified against the unpacked handoff):

```text
463a0439adb1ce0bbe1acd5d9fea6e5f509e983080c85637d5aaa245c5ff4658  mnist/mnist_train.npz
aa2ae2b9d184a54aeb901c5f8adc008c4e385e606f3ce0b8655b197e5f467fc6  mnist/mnist_test.npz
```

The handoff describes these as all digits 1, 7 and 9 from each original MNIST
split, plus fixed seeded samples of the other digits: 600 TRAIN and 150 TEST
per remaining class. Each archive contains uint8 28×28 raw `images`, `labels`,
and `original_indices`. These are **subsets of MNIST**, not the complete
60,000/10,000 dataset. Original TRAIN/TEST provenance is retained; indices from
different original splits are not interpreted as a shared global index space.

## Dataset attribution and licensing note

MNIST is the handwritten digit dataset associated with Yann LeCun and Corinna
Cortes, derived from NIST data. Source links:

- [MNIST homepage](http://yann.lecun.com/exdb/mnist/)
- [Keras MNIST documentation](https://keras.io/api/datasets/mnist/)
- [Creative Commons Attribution–ShareAlike 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

The source handoff README identifies MNIST as **CC BY-SA 3.0**, citing the
Keras documentation. That documentation was checked when preparing this
package and explicitly names this license and the MNIST copyright holders.
This provenance note preserves that attribution and license designation; it
does not convert the dataset to the MIT license used for the new code.
When redistributing these MNIST subsets or adapted data, retain attribution,
the dataset license link, and a description of the subset/transformation.

The source README's claim that its source IDX bytes were unmodified is a
handoff provenance statement. This package verifies the supplied NPZ bytes
and their equality to the handoff; it has not re-downloaded and independently
reconstructed every IDX-to-NPZ transformation.

## Transformations and data access

The NPZ bytes remain unchanged. At runtime, `data.py` resizes images to 32×32
using PIL bilinear interpolation, converts to pixels in [0,1], and uses fixed
state normalization `state = 2*pixels - 1`. It does **not** reuse the old
learned min/max scaler. Smaller synthetic test images are separate fixtures.

Only original TRAIN data is split into FIT and VAL using the frozen split
seed. FIT supplies DSBM endpoint distributions, evaluator training data, and
the separately privileged supervised oracle. VAL is used for model selection,
threshold calibration and pre-registered quality gates. Original TEST remains
evaluation-only. RL receives source examples and terminal scores from the
frozen evaluator; it does not receive subtype target examples. The oracle's
additional real FIT target access is recorded explicitly.

## Earlier checkpoint caveat

The source handoff also contained an independent reproduction from
[Schrodinger-Bridge-Flow-PyTorch](https://github.com/1257813194/Schrodinger-Bridge-Flow-PyTorch)
at commit `0e4649ccd86083e480e32466d1af4073a0cb6593`, with its own MIT code.
That was not an official DSBM checkpoint. Its sampler used nonstandard
`sqrt(eps)*dt` noise and a deterministic final step. Those weights, scaler,
sampler and code are not initialization dependencies here. The new package
trains independent DSBM-IMF networks from scratch and uses standard EM noise
`sigma*sqrt(dt)` on every step, as specified in `docs/DSBM.md`.
