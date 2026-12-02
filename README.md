# drowsy_v2
Re-implementation of the MG-YOLOv8 temporal fatigue stage + fixes. See REPORT.md.

    pip install -r requirements.txt
    python check_paper.py            # recompute the paper's Table 10 from its Tables 2-3
    python run_experiment.py         # ~6 min, writes results.pkl; then:  python report.py   -> results.md/png
    python augment_test.py           # noise-augmentation mitigation test (needs results.pkl)
    python train_deploy.py && python live_demo.py    # webcam demo (untested on real camera)

Layout: drowsy/synth.py (simulator) · events.py (detectors, calibration) · pipeline.py (features, fusion, CV, metrics)
· frontend.py (MediaPipe) · monitor.py (online) .
