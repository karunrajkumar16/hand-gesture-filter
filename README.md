<div align="center">

# Hand Gesture Filter

### Real-Time Hand Gesture Controlled AR Visual Effects

<p>
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=flat-square&logo=python">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-red?style=flat-square&logo=opencv">
  <img src="https://img.shields.io/badge/MediaPipe-Hand%20Tracking-orange?style=flat-square">
  <img src="https://img.shields.io/badge/NumPy-Image%20Processing-blue?style=flat-square&logo=numpy">
</p>

<p>
  A real-time computer vision application that uses hand gestures
  to create a floating AR frame with procedural visual effects.
</p>

</div>

---

## Overview

Hand Gesture Filter combines **hand tracking, gesture recognition,
perspective transformation, and procedural image processing** to create
an interactive AR visual experience.

The application runs completely locally using **OpenCV, MediaPipe, and NumPy**.

---

## Features

- Real-time two-hand gesture tracking
- Gesture-controlled AR frame
- Pinch gesture for filter switching
- 20+ procedural visual effects
- Perspective-aware rendering
- One-Euro landmark smoothing
- Real-time FPS monitoring
- CPU-friendly processing
- Fully offline — no API keys or cloud services

---

## How It Works

```text
Webcam
   ↓
MediaPipe Hand Tracking
   ↓
One-Euro Smoothing
   ↓
Gesture Detection
   ↓
4-Point Quadrilateral
   ↓
Perspective Crop
   ↓
Procedural Filter
   ↓
Perspective Warp
   ↓
AR Compositing
   ↓
Live Display
