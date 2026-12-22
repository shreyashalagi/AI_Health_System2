# 🩺 AI Health Prediction System (AI_HPS)

A Django-based healthcare web application that integrates machine learning models and AI clinical diagnostics for symptom evaluation, disease risk screening, and home remedy recommendations.

---

## 🚀 Features

- **Machine Learning Symptom Assessment**:
  - Multi-symptom classifier predicting risks for conditions such as **Influenza**, **Malaria**, **Diabetes**, **Hypertension**, and baseline wellness.
  - Interactive symptom tags for quick evaluation.
- **AI Health Diagnostics**:
  - Provides structured medical remedies, clinical precautions, and emergency warning flags.
  - Supports Google Gemini API (via `.env`) with an offline clinical intelligence fallback.
- **Patient Dashboard & Authentication**:
  - User registration, login, logout, and persistent profile dashboard.
  - Secure session handling and validation feedback.

---

## 🛠️ Project Structure

```
AI_Health_System/
├── health_app/              # Main Django application
│   ├── data/archive/        # Dataset archive (e.g. diabetes.csv)
│   ├── migrations/          # Database migrations
│   ├── templates/           # Clean HTML templates
│   │   ├── index.html       # Landing page
│   │   ├── login.html       # Account authentication
│   │   ├── signup.html      # User registration
│   │   ├── predict.html     # AI/ML symptom checker
│   │   └── profile.html     # Patient dashboard
│   ├── models.py            # UserProfile schema
│   ├── urls.py              # Application routes
│   └── views.py             # View controllers and prediction pipeline
├── model/
│   └── model.pkl            # Trained Random Forest classifier
├── myproject/               # Django project settings & root URLs
├── scripts/                 # Standalone utilities and experiment scripts
├── venv/                    # Virtual environment
├── .env                     # Environment variables (API keys, debug)
├── .env.example             # Template for environment configuration
├── db.sqlite3               # SQLite database
├── manage.py                # Django CLI entry point
├── run_server.bat           # Development server launcher
└── train_ai.py              # ML training and model generation script
```

---

## 💻 How to Run

### Option 1: Quick Launch
Double-click `run_server.bat` in either `D:\aihps\` or inside `AI_Health_System\`.

### Option 2: Manual Terminal
```bash
cd "D:\aihps\AI_HPS (main project)\AI_HPS\AI_HPS\AI_Health_System"
venv\Scripts\activate
python manage.py runserver 127.0.0.1:8000
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

---

## 🔑 Environment Configuration (`.env`)

Add your Google Gemini API key to `.env` (optional, high-fidelity offline fallback is active by default):
```env
SECRET_KEY=your-django-secret-key
DEBUG=True
GEMINI_API_KEY=your_gemini_api_key_here
```
