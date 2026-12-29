# Analysis

Scripts for the figures and the numbers of the thesis. They need numpy, pandas and
matplotlib (`requirements.txt`). The options of each script are in the comment at the top
of the file.

## Figures

Each figure is a Makefile target and ends up in `img/`. The data release is enough to draw
them, there is no need to run the campaigns. From the root of the repo:

```sh
mkdir -p data
curl -L https://github.com/mmazz/fi-ckks/releases/download/TAG_V30/thesis-data.tar.gz | tar -xzm -C data
cd analysis
make ch1 ch2 nn RES1=../data/client RES2=../data/server RES_NN=../data/nn
make c1_fig07 RES1=../data/client     # just one
```

Without those variables, make reads the campaign output in `../results_client`,
`../results_server` and `../results_NN`.

| Target | Figures | Scripts |
|---|---|---|
| `ch1` | faults on the client side | `bit_curve.py`, `encode_shift.py`, `limb_curve.py`, `slot_share.py` |
| `ch2` | faults inside the server operations | `step_heatmap.py`, `bit_curve.py`, `limb_curve.py` |
| `nn` | neural network | `nn_sdc_curve.py` |

The targets also draw some figures that are not in the thesis.

## Numbers

These work with the release:

- `p_sdc.py`: P(SDC) of one experiment. For the network it gives the probability of
  changing the class.
- `nn_coeff0.py`: faults in coefficient 0 of the network, and how many of them the
  OpenFHE detector misses.
- `master_curve.py`: compares the one-bit law of the model with the measurements.
- `theory_check.py`: checks the model on a toy CKKS. It doesn't need data.

```sh
python3 p_sdc.py --results ../data/nn --where library=heaanNN stage=encrypt_c0
python3 nn_coeff0.py --coeff0 ../data/nn_coeff0 --random ../data/nn
python3 master_curve.py --client ../data/client --server ../data/server
```

The rest need the raw results, because the release has the repetitions already averaged:

- `count_campaigns.py`: number of configurations and injections.
- `slot_stats.py`: how many slots a fault damages.
- `nn_accuracy.py`: accuracy of the networks without faults.

### Plaintext of the correct logit

A fault in the decrypted plaintext changes the class more or less often depending on the
key seed. `nn_decode_per_seed.py` measures it for each seed. `nn_decode_sign.py` shows
that it depends on the sign of the change in the logit.

```sh
python3 nn_decode_per_seed.py
python3 nn_decode_sign.py --plot 1 0     # seed 1, image 0
```

### OpenFHE detector

`detector_dump.py` puts the detections of all the OpenFHE campaigns in one csv, and the
other two read it. `detector_threshold.py` gives the largest error that was not detected.
`detector_coeff0_split.py` looks only at coefficient 0 of c0, with the bit inside or
outside the modulus of its limb.

```sh
python3 detector_dump.py ../results_client ../results_server ../results_NN -o detector_cells.csv.gz
python3 detector_threshold.py detector_cells.csv.gz
python3 detector_coeff0_split.py detector_cells.csv.gz
```
