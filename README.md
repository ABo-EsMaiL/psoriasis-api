# 🩺 Psoriasis Classification API

A production-ready, containerized RESTful API for classifying Psoriasis skin conditions into 12 distinct categories. This project bridges the gap between Deep Learning research and real-world software engineering by serving a Vision Transformer (ViT) / CNN hybrid model via a lightweight, high-performance web server.

![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-green.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)
![TFLite](https://img.shields.io/badge/TFLite-Inference-orange.svg)

## 🌟 Overview
This system was originally developed as a medical diagnostic assistant achieving high accuracy on a 12-class dataset. To make it deployment-ready and cross-platform, the model was optimized using **TensorFlow Lite (TFLite)** and wrapped in a **FastAPI** backend, fully containerized with **Docker** for seamless integration into any microservices architecture.

## 🛠️ Tech Stack
- **Backend Framework:** FastAPI, Uvicorn
- **AI/ML Engine:** TensorFlow Lite (TFLite), Pillow, NumPy
- **DevOps & Deployment:** Docker
- **Language:** Python 3.10+

## 🚀 Features
- **High-Performance Inference:** Utilizes TFLite for fast, memory-efficient CPU predictions.
- **Asynchronous Processing:** Built with FastAPI to handle concurrent image uploads seamlessly.
- **Containerized:** Fully Dockerized environment ensuring consistency across local, staging, and production servers.
- **Automated Resource Management:** Implements secure temporary file handling and automatic cleanup to prevent disk overflow.
- **Interactive Documentation:** Auto-generated Swagger UI for easy API testing.

## 📂 Project Structure
```text
psoriasis-api/
├── models/
│   └── model.tflite         # Optimized TFLite model
├── main.py                  # FastAPI application and endpoints
├── inference.py             # Model loading and preprocessing logic (OOP)
├── Dockerfile               # Containerization instructions
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation