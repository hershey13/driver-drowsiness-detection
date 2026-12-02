# Real-Time Driver Drowsiness Detection System

A webcam-based system that detects driver fatigue in real time. Unlike fixed-threshold approaches, it **calibrates to each individual driver** and classifies their state as **Alert**, **Fatigued** or **Drowsy**.

> Research prototype built as a B.Tech minor project at Bharati Vidyapeeth's College of Engineering, New Delhi. Not a certified safety system.

## Problem

- **Every driver is different.** Eye size, resting mouth shape and head position vary, so one fixed threshold fails for some people.
- **Talking mimics yawning.** Both open the mouth, so systems that cannot tell them apart raise false alarms.
- **Cameras and lighting vary.** Webcams run at different frame rates, and night driving makes faces hard to track.

## Key Features

- **Personal calibration:** builds each driver's own eye, mouth and head baseline in the first 30–60 seconds.
- **Learned fusion:** a trained model combines the signals, replacing hand-picked weights.
- **Speech-aware yawn detection:** a trained model separates yawning from talking.
- **Nods, not glances:** sideways mirror glances are ignored.
- **Instant safety guards:** microsleep, distraction, backup yawn and break-reminder alerts.
- **Low-light enhancement** for night driving.
- **Voice alerts** in English and Hindi.
- **Trip report** with a timeline and CSV output.
