# Multilingual Medical Chatbot (SIH 2025)

Multilingual public-health chatbot built for Smart India Hackathon 2025. Covers 102 diseases from an ICD-10-based local database, integrates public medical APIs (OpenFDA, RxNorm, MeSH/PubMed), and supports 12 Indian languages across web, WhatsApp, and SMS channels.

![Python](https://img.shields.io/badge/Python-3.12+-blue)
![NLP](https://img.shields.io/badge/Models-BioBERT%20%7C%20ClinicalBERT-green)
![Database](https://img.shields.io/badge/Database-102%20Diseases-orange)
![Languages](https://img.shields.io/badge/Languages-12%20Indian-red)
![APIs](https://img.shields.io/badge/APIs-FDA%20%7C%20RxNorm%20%7C%20MeSH-purple)

## Overview

- **Disease & Symptom Knowledge Base:** 102 diseases and 20 symptom profiles stored in SQLite via SQLAlchemy, backed by live lookups to OpenFDA, RxNorm, MeSH/PubMed, and Monarch Disease Ontology.
- **Medical NLP:** Uses BioBERT, ClinicalBERT, PubMedBERT, and SentenceTransformers for intent classification, entity extraction, and confidence scoring.
- **Multilingual Support:** Language detection (`langdetect`) and translation across English, Hindi, Bengali, Telugu, Marathi, Tamil, Gujarati, Kannada, Malayalam, Punjabi, Odia, and Assamese.
- **Channels & Monitoring:** FastAPI backend with a web chat UI, analytics dashboard, WhatsApp Business API webhook, and Twilio SMS integration.

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   WhatsApp API  │    │   SMS Service   │    │   Web Interface │
└─────────┬───────┘    └─────────┬───────┘    └─────────┬───────┘
          │                      │                      │
          └──────────────────────┼──────────────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │     FastAPI Server      │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │   Health Chatbot Core   │
                    │  (NLP & Intent Router)  │
                    └────────────┬────────────┘
                                 │
          ┌──────────────────────┼──────────────────────┐
          │                      │                      │
┌─────────▼───────┐    ┌─────────▼───────┐    ┌─────────▼───────┐
│ Health Data     │    │ Translation     │    │ Database        │
│ Service         │    │ Service         │    │ Manager         │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## Tech Stack

- **Backend:** Python, FastAPI, SQLite, SQLAlchemy
- **NLP / ML:** BioBERT, ClinicalBERT, PubMedBERT, SentenceTransformers, spaCy, scikit-learn, NumPy, Pandas
- **External APIs:** OpenFDA, RxNorm, MeSH/PubMed, Monarch Disease Ontology, WhatsApp Business API, Twilio, Google Translate API
- **Frontend:** HTML5, JavaScript, Bootstrap, WebSockets

## Setup

### Prerequisites
- Python 3.9+ (3.12 recommended)
- Docker and Docker Compose (optional)
- WhatsApp Business API / Twilio / Google Translate credentials (optional for channel integrations)

### Installation

```bash
git clone https://github.com/ArshCipher/SIH.git
cd SIH

pip install -r requirements.txt
python -m spacy download en_core_web_sm

cp config.env.example .env
# Edit .env with your API keys and tokens

python -c "from chatbot.database import DatabaseManager; DatabaseManager()"
```

## Running the App

### Local
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- API docs (Swagger): `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- Analytics dashboard: `http://localhost:8000/analytics/dashboard/html`

### Docker
```bash
docker build -t health-chatbot .
docker run -p 8000:8000 health-chatbot
```

Or with Docker Compose:
```bash
docker-compose up -d
```

## Configuration

Key environment variables in `.env`:

```env
DATABASE_URL=sqlite:///./health_chatbot.db

# WhatsApp Business API
WHATSAPP_API_URL=https://graph.facebook.com/v18.0
WHATSAPP_ACCESS_TOKEN=your_token
WHATSAPP_PHONE_NUMBER_ID=your_id
WHATSAPP_VERIFY_TOKEN=your_verify_token

# Twilio SMS
TWILIO_ACCOUNT_SID=your_sid
TWILIO_AUTH_TOKEN=your_token
TWILIO_PHONE_NUMBER=your_number

# External Health & Translation APIs
HEALTH_API_BASE_URL=https://api.example-health.gov.in
HEALTH_API_KEY=your_key
GOOGLE_TRANSLATE_API_KEY=your_key

# Chatbot settings
CHATBOT_CONFIDENCE_THRESHOLD=0.7
MAX_CONVERSATION_HISTORY=10
DEFAULT_LANGUAGE=en
```

## API Endpoints

### Chat & Health Data
- `POST /chat` - Main conversational endpoint
- `POST /health-query` - Structured health queries
- `GET /vaccination-schedule/{age_group}` - Age-specific vaccination schedules
- `GET /disease-info/{disease_name}` - Disease details (symptoms, prevention, treatment)
- `GET /outbreak-alerts` - Active outbreak alerts

### Webhooks
- `POST /whatsapp/webhook` - WhatsApp Business webhook
- `POST /sms/webhook` - Twilio SMS webhook

### Analytics
- `GET /analytics/dashboard` - Analytics JSON payload
- `GET /analytics/dashboard/html` - HTML analytics dashboard
- `GET /analytics/effectiveness` - Confidence and response metrics

## Supported Languages

| Language | Code |
|----------|------|
| English | `en` |
| Hindi | `hi` |
| Bengali | `bn` |
| Telugu | `te` |
| Marathi | `mr` |
| Tamil | `ta` |
| Gujarati | `gu` |
| Kannada | `kn` |
| Malayalam | `ml` |
| Punjabi | `pa` |
| Odia | `or` |
| Assamese | `as` |

## Testing

```bash
pytest
pytest --cov=chatbot
pytest tests/test_core.py
```

## License

MIT License. See [LICENSE](LICENSE) for details.
