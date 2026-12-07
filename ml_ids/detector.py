"""Phase 5: score live flows with the trained model.

TODO (Sunday):
  - Load models/model.joblib once.
  - score(flow) -> probability the flow is an attack, from features.extract(flow).
  - If probability >= threshold, write an alert (process, endpoints, confidence)
    to logs/alerts.log and print it.
"""
