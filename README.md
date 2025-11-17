[README.md](https://github.com/user-attachments/files/23577684/README.md)
# Livestock Weight Estimation — Fullstack (Backend + Frontend)

This repository contains a demo full-stack scaffold for **photo-based livestock weight estimation**:
- FastAPI backend (segmentation -> feature extraction -> lightweight PyTorch weight predictor)
- React + Vite frontend (image upload -> display prediction)
- Model training skeleton and notes

**Important:** The provided weight predictor is a placeholder. Replace `model/weight_predictor_example.pt` with a trained model checkpoint before using in production.

## Quick start (dev)
### Backend
```
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r app/requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
### Frontend
```
cd frontend
npm install
npm run dev
```
Or use `docker-compose up --build` (requires Docker).

## Repo layout
See file tree in the canvas or explore the folders.
