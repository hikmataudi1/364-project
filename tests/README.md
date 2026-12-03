# Live-session regression checks

From the repository root, install the server dependencies and HTTPX into your
Python environment, then run the tests:

```powershell
python -m pip install -r deploy/server/requirements.txt httpx
python -m unittest discover -s tests -v
```

The suite checks closing a bite/sip at Stop, empty and repeated stops, pending
look-ahead, rejecting replay uploads into used sessions, and finalization across
all five tracked gesture models. API requests run in-process; no cloud account
or real recording is required.

Known-label fixtures establish event boundaries independently of learned model
accuracy. Real-checkpoint checks use generated motion only. These tests do not
establish watch accuracy or real-phone performance. At the end of a recording,
future context is unavailable; final model labels use the model's existing
end-of-recording behavior.
