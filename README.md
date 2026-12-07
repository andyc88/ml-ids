# ml-ids

Real-time detection of suspicious network connections using machine learning.

ml-ids captures live packets, groups them into flows (one flow = one conversation, keyed by the 5-tuple), turns each finished flow into numeric features, and scores it with a Random Forest trained on the CICIDS2017 dataset. Flows that look like attacks (e.g. port scans) raise an alert naming the process involved.

## Pipeline

```
capture (scapy + Npcap) -> flow builder -> features -> Random Forest -> alerts
          psutil maps each flow to its process
```

## Status

- [x] Live capture and flow building
- [x] Feature extraction
- [ ] Training on CICIDS2017
- [ ] Live detection and alerts
- [ ] Evaluation: precision/recall on the test set, false alerts per hour on live traffic

## Setup (Windows)

1. Install [Npcap](https://npcap.com) (check "WinPcap API-compatible mode").
2. Create a virtual environment and install dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Open the terminal **as Administrator** (packet capture needs it).

## Run

```
python -m ml_ids.main
```

Prints each finished flow: process, endpoints, protocol, packets, size, duration.

## Tests

```
python -m pytest
```

## Layout

| Path | Purpose |
| --- | --- |
| `ml_ids/capture.py` | Live packet capture, header fields only |
| `ml_ids/flows.py` | Groups packets into bidirectional flows, closes them on FIN/RST/idle |
| `ml_ids/process_map.py` | Maps local ports to process names |
| `ml_ids/features.py` | Flow -> feature row (CICIDS2017 column names) |
| `ml_ids/train.py` | Trains and saves the model |
| `ml_ids/detector.py` | Scores live flows, raises alerts |
| `ml_ids/main.py` | Wires the pipeline together |
| `tests/` | Unit tests |
| `data/` | CICIDS2017 CSVs (not committed) |
| `models/` | Trained model (not committed) |

## Ethics

Only scan machines and networks you own or have permission to test.

## License

MIT. See [LICENSE](LICENSE).
