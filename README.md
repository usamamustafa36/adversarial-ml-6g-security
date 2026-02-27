<div align="center">

# Adversarial ML Attacks on 6G RF Beamforming Systems

**Evaluating the vulnerability of AI-driven 6G physical layer components to adversarial perturbations, with empirical defense analysis**

[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Domain](https://img.shields.io/badge/Domain-6G%20Security%20%7C%20Adversarial%20ML-blueviolet)]()
[![Dataset](https://img.shields.io/badge/Dataset-DeepMIMO%20%7C%20Synthetic%20IQ-blue)](https://deepmimo.net/)

</div>

---

## Research Motivation

Sixth-generation (6G) wireless networks rely heavily on machine learning for critical physical layer tasks — including beamforming, resource scheduling, and interference management. This dependence on learned models introduces a new threat surface: **adversarial machine learning attacks** that can degrade network performance by manipulating the inputs to these models.

This project provides a comprehensive empirical study of adversarial attacks on AI-based RF beamforming prediction in 6G scenarios, evaluating both the fragility of standard models and the effectiveness of adversarial training as a defense mechanism.

---

## Research Contributions

1. **Adversarial vulnerability analysis** of deep neural network beamforming predictors under FGSM and PGD attacks across multiple perturbation strengths (ε).

2. **Synthetic IQ dataset generation** with realistic 6G channel impairments — supporting reproducible benchmarking without proprietary datasets.

3. **DeepMIMO integration** for evaluation under ray-traced, geometry-consistent 6G channel conditions.

4. **Empirical defense evaluation** showing that adversarial training improves robustness by up to 4.94% (MSE reduction) while preserving normal performance.

5. **Generalization analysis** — measuring how adversarially trained models perform on unseen attack perturbation levels.

---

## Attack Models Implemented

| Attack | Description | Key Parameter |
|---|---|---|
| **FGSM** | Fast Gradient Sign Method — single-step L∞ perturbation | ε (perturbation magnitude) |
| **PGD** | Projected Gradient Descent — iterative, stronger multi-step attack | ε, α (step size), iterations |

Both attacks target the MSE loss of the beamforming prediction task, perturbing IQ signal inputs to degrade codeword selection accuracy.

---

## Results Summary

### Beamforming Prediction (MSE — lower is better)

| Scenario | MSE |
|---|---|
| Normal training (no attack) | **0.0909** |
| Under FGSM attack (ε=0.1) | 0.0916 |
| Under PGD attack (ε=0.1) | 0.0921 |
| **Adversarial training defense** | **0.0864** ← best (+4.94% improvement) |

> Adversarial training improves model robustness while achieving lower MSE than the standard baseline — demonstrating that adversarial training can act as an implicit regularizer for beamforming tasks.

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     6G Security Analysis Pipeline                 │
│                                                                   │
│  ┌─────────────┐    ┌──────────────────────────────────────┐    │
│  │ IQ Dataset  │    │         Dataset Generation            │    │
│  │  (Synthetic │───▶│  - BPSK, QPSK, 8PSK, 16QAM, 64QAM   │    │
│  │  + DeepMIMO)│    │  - SNR range: 5–25 dB                │    │
│  └─────────────┘    │  - AWGN + frequency/phase offsets     │    │
│                     └───────────────────┬────────────────────┘    │
│                                         │                          │
│                     ┌───────────────────▼────────────────────┐    │
│                     │    Beamforming Prediction Model         │    │
│                     │    Dense(100) × 4 → Dense(512)          │    │
│                     │    Dropout(0.2) regularization           │    │
│                     └───────────────────┬────────────────────┘    │
│                                         │                          │
│               ┌─────────────────────────▼──────────────────────┐  │
│               │              Attack Evaluation                   │  │
│               │  ┌────────────┐  ┌────────────┐                │  │
│               │  │    FGSM    │  │    PGD     │                │  │
│               │  │  (1-step)  │  │ (iterative)│                │  │
│               │  └─────┬──────┘  └────┬───────┘                │  │
│               └────────┼──────────────┼────────────────────────┘  │
│                        │              │                             │
│               ┌─────────▼──────────────▼────────────────────────┐  │
│               │         Adversarial Training Defense              │  │
│               │  Train on {original ∪ adversarial} examples       │  │
│               └──────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

---

## Synthetic Dataset Specification

| Parameter | Value |
|---|---|
| Modulation schemes | BPSK, QPSK, 8PSK, 16QAM, 64QAM |
| SNR range | 5–25 dB |
| Sample length | 128 complex IQ samples |
| Channel impairments | Frequency offset, phase offset, amplitude scaling |
| Noise model | Additive White Gaussian Noise (AWGN) |
| Beamforming codebook | 512 codewords, 4 base stations |

---

## Neural Network Architecture

```python
model = Sequential([
    Dense(100, activation='relu', input_shape=(sample_dim,)),
    Dropout(0.2),
    Dense(100, activation='relu'),
    Dropout(0.2),
    Dense(100, activation='relu'),
    Dropout(0.2),
    Dense(100, activation='relu'),
    Dropout(0.2),
    Dense(512, activation='relu')   # Output: 512 beamforming codewords
])
```

---

## Installation & Usage

### Requirements

```bash
pip install tensorflow scipy numpy keras tqdm scikit-learn matplotlib pandas seaborn deepmimo
```

### Run the Complete Analysis

```bash
git clone https://github.com/usamamustafa36/adversarial-ml-6g-security.git
cd adversarial-ml-6g-security
python3 main.py
```

**Output:**
1. Loads or generates the synthetic IQ dataset
2. Trains a beamforming prediction model
3. Applies FGSM and PGD attacks at multiple ε values
4. Runs adversarial training defense
5. Generates comparative performance plots (`6g_security_results.png`)
6. Saves results to `.pkl` for further analysis

### Key Configuration Parameters

```python
SAMPLE_LENGTH = 128     # IQ sample length
NUM_BEAMS     = 512     # Beamforming codebook size
NUM_BS        = 4       # Number of base stations
EPSILON       = 0.1     # FGSM/PGD attack strength
PGD_STEPS     = 10      # PGD iterations
PGD_ALPHA     = 0.01    # PGD step size
```

---

## Project Structure

```
adversarial-ml-6g-security/
├── main.py                            # Main analysis script (2,100+ lines)
├── methodlogy_framework_diagram.py    # Framework visualization
├── README.md
├── 6g_security-main/
│   ├── synthetic.py                   # IQ dataset generation
│   ├── dataset_utils.py               # Data preprocessing utilities
│   └── 6g-ai-security.ipynb          # Exploratory Jupyter notebook
├── deepmimo_scenarios/                # DeepMIMO channel scenario configs
└── results/                          # Generated plots and metrics
```

---

## Security Implications for 6G

This work highlights several key security concerns for AI-native 6G networks:

| 6G Component | Vulnerability | Mitigation |
|---|---|---|
| Beamforming prediction | FGSM/PGD degrade codeword selection | Adversarial training |
| ML-based resource scheduling | Input manipulation corrupts allocation | Input anomaly detection |
| Signal classification | Adversarial IQ samples cause misclassification | Ensemble + preprocessing |
| Network optimization | Poisoning attacks on training data | Robust training pipelines |

---

## Related Research Areas

- Adversarial robustness in wireless communications
- Physical layer authentication and integrity
- Secure AI for network management
- Federated learning security in 6G
- Intelligent reflecting surface (IRS) security

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Citation

If you use this codebase in your research, please cite:

```bibtex
@software{mustafa2025adversarial6g,
  author  = {Mustafa, Usama},
  title   = {Adversarial ML Attacks on 6G RF Beamforming Systems},
  year    = {2025},
  url     = {https://github.com/usamamustafa36/adversarial-ml-6g-security}
}
```

---

<div align="center">

**Adversarial ML · 6G Security · Physical Layer AI · Wireless Communications**

</div>
