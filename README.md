[Français](README.fr.md)

# Defect detection in ultrasonic signals with a 1D CNN

An end-to-end ML engineering project: simulate ultrasonic inspection signals (A-scans), train a 1D convolutional neural network that detects defects, evaluate it honestly, test its robustness up to adversarial attacks, then compress and deploy it (ONNX, INT8 quantization, C++ without any library, Flask API on Azure with Terraform and GitHub Actions).

**The data is simulated.** The project is meant to learn and demonstrate a method, not to claim expertise in non-destructive testing. The "Limitations" section details what it does not prove.

## Results at a glance

| | |
|---|---|
| Test accuracy (threshold 0.5) | 0.893, 95% confidence interval: 0.878 to 0.905 |
| Test AUC | 0.958 |
| At the inspection threshold (0.15) | 97% of defects detected (30 missed out of 1,008), 38% false alarms |
| Classical method (fixed gate) | 0.65 accuracy |
| INT8 quantized model | 56 KB instead of 162, 2 times faster, no additional missed defect |
| Pure C++ inference | identical to PyTorch within 2 × 10⁻⁶ |
| [Deployment on Azure](#deployment-on-azure) | automatic and passwordless, about 12 min to rebuild everything from the code |
| Attack through the API alone | copy of the model at 85% in 30 seconds, 17% of defects masked |

## The problem

A probe sends an ultrasonic pulse into a part and records the echoes. On an A-scan, the large peak around sample 50 is the echo from the entry surface; a weaker peak, further along, is the echo from the back of the part, whose position depends on its thickness. A defect adds a small echo between the two and weakens the back-wall echo. The task: classify each signal as sound or defective.

![Six simulated signals, sound and defective](sorties/exemples_signaux.png)

The difficulty comes from variability. From one part to another, the back-wall echo moves over nearly 200 samples, and some defects have an echo weaker than the noise. With more noise (`difficulte=2.0`), no defect can be spotted by eye anymore.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.14 on an Apple Silicon Mac. On a slow connection, `pip install --timeout 120 -r requirements.txt` avoids timeout errors.

## Running (in order)

```bash
python simulateur.py           # example signal images
python 00_backprop_numpy.py    # backpropagation by hand
python 01_premier_reseau.py    # first PyTorch network
python 02_baseline.py          # methods without a neural network
python 03_train_cnn.py         # CNN training
python 04_evaluation.py        # metrics, threshold, confidence interval
python 05_robustesse.py        # noise, calibration, shift, adversarial attack
python 06_export_onnx.py       # export to ONNX format
python 07_quantification.py    # pruning, INT8 quantization, latency
python 08_api_flask.py --test  # diagnostic API (or without --test to run it)
python 09_extraction.py        # model extraction demonstration through the API
pytest -v                      # API tests
cd cpp && python exporter_poids.py && g++ -O2 -std=c++17 -o infer infer.cpp && ./infer
```

`03_train_cnn.py` automatically uses the GPU of Apple Silicon Macs (PyTorch's MPS backend) and falls back to the CPU elsewhere. On a MacBook Pro M5, 60 epochs take 23 seconds on MPS; the starting model, smaller, needed about 240 on the CPU. With the same seed on the same machine, training is reproducible down to the byte.

## The selected model

A 1D CNN with 5 blocks [convolution, ReLU, max-pooling] with kernels of 15 samples, followed by a global average and a linear layer: 40,593 parameters (`modele.py`). The same filter slides over the whole signal, which makes it possible to recognize an echo wherever it is.

The settings were chosen on the **validation** set, one at a time. The test set was used only for the final measurement.

| Configuration | Parameters | Best val loss | Val accuracy |
|---|---|---|---|
| 4 blocks, kernel 9 (starting model) | 15,169 | 0.332 | 0.864 |
| 4 blocks, kernel 15 | 25,201 | 0.294 | 0.877 |
| 5 blocks, kernel 15 (selected) | 40,593 | 0.273 | 0.883 |

The kernel of 15 covers nearly two oscillations of the pulse; with 5 blocks, the receptive field (466 samples) covers almost the whole useful signal.

Training uses data augmentation: for each mini-batch, a random gain (0.7 to 1.3) and random Gaussian noise (standard deviation up to 0.1). Adversarial training (FGSM, ε = 0.02) was also tried and then discarded: it clearly improves resistance to that attack, but loses 9 points of recall on normal signals.

![Training curves](sorties/courbes_entrainement.png)

## Results on the simulated test set

| Method | Accuracy | AUC |
|---|---|---|
| Fixed gate with threshold (classical method) | 0.65 | 0.70 |
| Logistic regression on the raw signal | 0.51 | 0.50 |
| Selected 1D CNN, threshold 0.5 | 0.89 (95% CI: 0.88 to 0.91) | 0.96 |

The confidence interval comes from a bootstrap (1,000 draws with replacement from the 2,000 test signals).

The fixed gate monitors a fixed time window: it misses deep defects and cannot be widened without catching the back-wall echo, which changes position. Logistic regression gives a fixed weight to each position of the signal and cannot recognize an echo "somewhere".

In inspection, missing a defect costs far more than a false alarm. The decision threshold is therefore chosen on the validation set to detect at least 95% of defects: at 0.15, the model misses 30 defects out of 1,008 (recall 0.970), at the cost of 38% false alarms (precision 0.721). Requiring 99% recall raised false alarms to 68% (measured before data augmentation was added).

These figures assume one defective part in two. With 1% defective parts, as in production, only about one alarm in 40 would be justified at the 0.15 threshold.

![ROC curve and confusion matrix](sorties/evaluation.png)

## Robustness

| Perturbation | Without augmentation | With augmentation (selected) |
|---|---|---|
| none | 0.892 | 0.893 |
| noise +0.1 | 0.716 | 0.736 |
| amplitude ×0.7 (poor calibration) | 0.844 | 0.890 |
| shift of 15 samples | 0.887 | 0.888 |
| FGSM adversarial attack, ε = 0.02 | 0.372 | 0.435 |

Augmentation makes the model almost insensitive to a 30% calibration error, at no cost on normal signals. The model remains very fragile against an adversarial attack: a 2% perturbation, invisible to the eye, drops it below chance, even when it respects the zone that normalization erases.

![Robustness to noise and to the adversarial attack](sorties/robustesse.png)

## Optimization

| | Accuracy | Recall at threshold 0.15 | Latency per signal | Size |
|---|---|---|---|---|
| ONNX float32 | 0.893 | 0.970 | 0.05 ms | 162 KB |
| ONNX INT8 (static quantization) | 0.892 | 0.973 | 0.03 ms | 56 KB |
| C++ without any library, `-O2` | identical to PyTorch | | 1.9 ms | |

- The ONNX export gives the same outputs as PyTorch within 6 × 10⁻⁶.
- At the 0.15 threshold, the INT8 version misses 27 defects instead of 30, but its false alarms rise from 38.2% to 41.3%. This is the version the API uses.
- Pruning without retraining quickly degrades the model (0.82 with 50% of weights set to zero), but 3 epochs of retraining are enough to get back to 0.89 even with 70% of weights removed.
- Processing signals in batches divides the time per signal by three.
- The naive C++, written to understand each layer, is about 40 times slower than ONNX Runtime. A deliberate indexing bug makes it declare every part sound, without any error: only the comparison with PyTorch reveals it.

## API security

The API (`08_api_flask.py`) requires a key in the `X-API-Key` header, validates every input (512 finite, bounded numbers, with an entry echo), limits request size to 64 KB, logs each decision without keeping the signal (only a SHA-256 fingerprint) and exposes a `GET /sante` route that checks that the model still computes. Twenty `pytest` tests cover the key, invalid inputs and the logs.

`09_extraction.py` shows what it leaks. An attacker with only API access, using 6,000 unlabeled signals, trains in 30 seconds a copy at 85% accuracy (78.6% if they only receive the decision). By attacking this copy, they make 17% of detected defects pass as sound parts, versus 2% with random noise. The defenses: return only the decision to clients who do not need the probability, do not expose the threshold, authenticate and rate-limit requests per client, monitor the log. I have since added the API key, but not the rate limit. A client who has the key can therefore still carry out this attack.

## Deployment on Azure

The API runs on Azure Container Apps. Terraform describes the whole infrastructure (`infra/`), and GitHub Actions tests, scans and deploys each new version, with no Azure password stored in GitHub.

A 51-second demo, from the merge into `main` to the API's answer (captions in French):

https://github.com/user-attachments/assets/3bb80a82-8eaa-45d5-9282-e9ccd1d0a6fc

```mermaid
flowchart LR
    me([Me]) -->|terraform apply| infra[Infrastructure<br/>21 resources]
    me -->|merge into main| actions[GitHub Actions<br/>tests and Trivy scans]
    actions -->|image, OIDC login| acr[Container Registry]
    actions -->|new version| app[Container Apps<br/>Flask and ONNX API]
    acr -->|managed identity| app
    kv[Key Vault<br/>API key] -->|managed identity| app
    client([Client]) -->|HTTPS and API key| app
    app -->|JSON logs| logs[Log Analytics]
    app -->|5xx errors| alert[Azure Monitor<br/>email alert]
```

| Component | Role |
|---|---|
| Container Apps | runs the API on 0 or 1 instance depending on traffic |
| Container Registry | stores the images, tagged with the commit hash |
| Key Vault | stores the API key, generated by Terraform |
| Managed identities | one for the application, one for GitHub |
| Log Analytics | receives one JSON line per request, queried with KQL |
| Azure Monitor | sends an email on the first 5xx error |
| Azure Storage | stores the Terraform state, outside the Git repository |

### Security choices

GitHub holds no Azure password. It logs in through OIDC: Azure accepts a temporary token, provided it comes from the `main` branch of this repository.

Each identity has as few rights as possible. The application reads the vault and pulls images. GitHub can modify the application, the registry and the Terraform state, but cannot assign roles. So I run `terraform apply` myself, and the pipeline only runs `terraform plan`.

The rest comes down to a few rules:

- Without a configured API key, the API refuses every diagnostic. Only the health check (`GET /sante`) stays open.
- Trivy scans the Terraform code and the image. A high or critical finding stops the pipeline before deployment (for the image, only if a fix exists).
- GitHub Actions are pinned by commit hash, because a version tag can be moved to malicious code.
- The container runs without root, with read-only code and only the files the API needs.
- HTTP requests are redirected to HTTPS.

To test the blocking, I opened a pull request with a poorly protected storage account. Trivy found 4 problems in it, and the pipeline stopped before deployment:

![The pipeline stopped by Trivy](mesures/captures/chaine_bloquee.png)

The logs keep the reason for each refusal, without the received signal:

![KQL query on the API logs](mesures/captures/journaux_kql.png)

### Measurements

| | |
|---|---|
| Median latency seen by the client (Benin to Spain) | 170 and 181 ms over two runs |
| Median time in the server | 2.3 ms |
| Cold start (median of 5 trials) | 21.1 s, including about 16 s of preparation by Azure |
| Automatic deployment of a version | about 3 min |
| Full rebuild from the code | about 12 min, not counting one GitHub secret to update by hand |
| Alert after a real 500 error | 3 min 48 s |

Details and cost are in [`mesures/RESULTATS.md`](mesures/RESULTATS.md) (in French).

### What is missing for real production

- There is no private network. The Key Vault and the registry are reachable from the Internet, and only identities and roles protect them.
- There is no web application firewall and no rate limiting.
- Everything relies on a single region and a single instance. If either one goes down, the service is interrupted.
- All clients share the same API key. Each one should have its own identity.
- The Terraform state contains the API key in plain text. Access to the storage is restricted, but the pipeline must be able to read it.
- The API has only received test traffic, and I did not run a load test.

### Rebuilding everything

You need Terraform 1.17, Azure CLI, the Owner role on the subscription (to assign roles) and an Azure storage account for the state. For another account, change the storage in `infra/versions.tf` and `infra/github.tf`, the prefix in `infra/variables.tf`, the authorized repository in `infra/github.tf`, and the resource names in `.github/workflows/deploy.yml`.

```bash
az login
export ARM_SUBSCRIPTION_ID=$(az account show --query id -o tsv)
echo 'courriel_alerte = "address@example.com"' > infra/terraform.tfvars
terraform -chdir=infra init
terraform -chdir=infra apply
terraform -chdir=infra output github_client_id
```

Git ignores the `terraform.tfvars` file. In the GitHub Actions secrets, put this last value in `AZURE_CLIENT_ID` (it changes at each rebuild), and set `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` and `COURRIEL_ALERTE`. A push to `main` then deploys the API. To test it:

```bash
URL=$(terraform -chdir=infra output -raw url)
curl -i $URL/sante
curl -i -X POST $URL/diagnostic
```

The first command should return 200, and the second 401, since the key is missing.

`terraform -chdir=infra destroy` deletes everything except the state storage, in about 24 minutes.

## Limitations

Despite the motivations that gave rise to this project:

- **The data is simulated.** The simulator reproduces the general shape of an A-scan, not the real physics. A model that succeeds here may fail on real signals, and that is even the most likely outcome without adaptation.
- **A single type of defect.** In the simulator, a defect is always a copy of the entry pulse, with random amplitude and position, without type, size or orientation. Its echo and the shadow it casts on the back-wall echo are even drawn independently, which makes no physical sense. The network learned to recognize that particular defect.
- **Balanced classes.** The test set contains one defect in two; in production, defects are rare and precision collapses.
- **Perfect labels.** In reality, getting reliable labels requires experts and often costs more than everything else.
- **Choices made on a single training run.** Each configuration was trained only once; several differences between configurations are smaller than the measurement uncertainty (±1.4 points).
- **Augmentation tuned to the tested perturbations.** The gain and noise of the augmentation cover what `05_robustesse.py` measures afterwards; in the field, they should be chosen based on real conditions.
- **Adversarial robustness measured with a single attack.** FGSM is a simple attack; a stronger attack such as PGD would probably give worse results.
- **A demonstration deployment.** The API has no rate limiting and has only received test traffic. The latencies of the model alone were measured on a MacBook Pro M5, not on an embedded device.
- **I have not become a specialist in this field (non-destructive testing).** I learned a method: framing the problem, beating a simple baseline, training, evaluating honestly, testing robustness, optimizing, deploying and thinking about security.

## Repository structure

```
simulateur.py            generation of the simulated A-scan signals
modele.py                the 1D CNN
00_ to 09_*.py           the project steps, to run in order
cpp/                     C++ inference without any library
tests/test_api.py        API tests
sorties/                 figures, decision threshold (the models are regenerated by the scripts, except cnn_int8.onnx, the one the API uses)
Dockerfile               API image
infra/                   Azure infrastructure in Terraform
.github/workflows/       automatic tests, scans and deployment
mesures/                 latency, cold start, rebuild and cost
journal.md               learning journal
reponses_exercices.md    detailed answers to each step's exercises
```

## Documentation of the work

- [`journal.md`](journal.md): what I understood along the way, the mistakes I made and what they taught me.
- [`reponses_exercices.md`](reponses_exercices.md): my answers to each step's exercises, with the figures obtained.
