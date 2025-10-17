# 🛰️ Tello Swarm Controller

This repository provides a Python-based control system for orchestrating multiple :contentReference[oaicite:0]{index=0} drones in a synchronized swarm.  
It supports LED control, movement coordination, battery management, CCTV streaming, and an aerial **“wave” routine** for flight demonstrations.

---

## ✨ Features

- 🚁 **Multi-drone control** over local Wi-Fi network  
- 🟢 **Thread-safe UDP communication** with retry logic  
- 📡 **Shared state listener** (single UDP port) for all drones  
- 🎛️ **LED signaling** for status feedback  
- 🪄 **Pre-programmed wave routine** with collision prevention  
- 🧭 Position tracking and motion planning with minimum separation  
- 🧠 Graceful interrupt handling (`Ctrl+C` to land drones safely)  
- 📺 Optional multi-camera CCTV grid viewer with real-time telemetry overlay
