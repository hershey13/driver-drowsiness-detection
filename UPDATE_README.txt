Extract this zip INTO your existing drowsy_v2 folder (choose "replace" for files that already exist).
New files: drowsy/extras.py, drowsy/alerts.py, drowsy/ui.py, drowsy/trip_report.py
Replaced:  live_demo.py, drowsy/monitor.py, requirements.txt
If you extracted the earlier version, delete test_telegram.py (the Telegram feature has been removed).
Then:  pip install opencv-python mediapipe==0.10.14 joblib matplotlib
       python train_deploy.py --fast      (only if models_fast.joblib is missing)
       python live_demo.py
